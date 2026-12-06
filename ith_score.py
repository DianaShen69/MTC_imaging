import argparse
import csv
import logging
import os
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


IMAGE_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha")


def read_path(path):
    import SimpleITK as sitk

    if not path.is_dir():
        return sitk.ReadImage(str(path))

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(path))
    if len(series_ids) != 1:
        raise ValueError(f"Expected one DICOM series in {path}; found {len(series_ids)}.")
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path), series_ids[0]))
    return reader.Execute()


def stage_file(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        copyfile(source, destination)


def read_image(path):
    path = Path(path).resolve()
    if path.is_dir():
        volumes = [
            entry for entry in path.iterdir()
            if entry.is_file() and entry.name.lower().endswith(IMAGE_SUFFIXES)
        ]
        if len(volumes) > 1:
            raise ValueError(f"Multiple image volumes in {path}")
        if volumes:
            path = volumes[0]

    if os.name != "nt" or str(path).isascii():
        return read_path(path)

    with TemporaryDirectory(prefix="ith_") as directory:
        temporary = Path(directory)
        if not str(temporary).isascii():
            raise ValueError("Set TEMP to an ASCII path to read this image on Windows.")
        if path.is_dir():
            for index, entry in enumerate(entry for entry in path.iterdir() if entry.is_file()):
                stage_file(entry, temporary / f"{index}.dcm")
            return read_path(temporary)

        suffix = next((s for s in IMAGE_SUFFIXES if path.name.lower().endswith(s)), path.suffix)
        if suffix.lower() in (".mhd", ".nhdr"):
            raise ValueError("Use an ASCII path for detached image headers on Windows.")
        staged = temporary / f"image{suffix}"
        stage_file(path, staged)
        return read_path(staged)


def diameter_squared(roi, spacing):
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError
    from scipy.spatial.distance import pdist

    boundary = roi & ~ndimage.binary_erosion(roi)
    points = np.argwhere(boundary) * spacing[::-1]
    if len(points) > 2:
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:
            pass
    return pdist(points, "sqeuclidean").max(initial=0)


def select_axial_roi(image, mask):
    import numpy as np
    import SimpleITK as sitk

    dimensions = image.GetDimension()
    if dimensions not in (2, 3) or mask.GetDimension() != dimensions:
        raise ValueError("CT and mask must both be 2D or both be 3D.")
    if image.GetNumberOfComponentsPerPixel() != 1 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("CT and mask must be scalar images.")

    same_geometry = (
        image.GetSize() == mask.GetSize()
        and np.allclose(image.GetSpacing(), mask.GetSpacing(), rtol=0, atol=1e-4)
        and np.allclose(image.GetOrigin(), mask.GetOrigin(), rtol=0, atol=1e-4)
        and np.allclose(image.GetDirection(), mask.GetDirection(), rtol=0, atol=1e-6)
    )
    if not same_geometry:
        raise ValueError("CT and mask must be on the same physical grid.")

    if dimensions == 3:
        orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
            image.GetDirection()
        )
        if orientation != "LPS":
            image = sitk.DICOMOrient(image, "LPS")
            mask = sitk.DICOMOrient(mask, "LPS")

    spacing = image.GetSpacing()[:2]
    volume = sitk.GetArrayViewFromImage(image)
    roi_volume = sitk.GetArrayViewFromImage(mask) > 0
    if dimensions == 2:
        volume = volume[np.newaxis, ...]
        roi_volume = roi_volume[np.newaxis, ...]

    areas = roi_volume.sum(axis=(1, 2))
    slices = np.flatnonzero(areas)
    if not slices.size:
        raise ValueError("The mask contains no positive ROI pixels.")

    axial_index = max(
        slices,
        key=lambda index: (diameter_squared(roi_volume[index], spacing), areas[index]),
    )
    roi = roi_volume[axial_index]
    rows, columns = np.where(roi)
    if len(rows) < 3:
        raise ValueError("The selected ROI needs at least three pixels for clustering.")
    bounds = np.s_[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    plane = volume[axial_index][bounds].copy()
    roi = roi[bounds].copy()
    if not np.isfinite(plane[roi]).all():
        raise ValueError("The CT contains non-finite values inside the selected ROI.")
    return plane, roi, spacing


def extract_features(plane, roi, spacing):
    import numpy as np
    import SimpleITK as sitk
    from radiomics import firstorder, glcm, gldm, glrlm, glszm, ngtdm
    from threadpoolctl import threadpool_limits

    if version("pyradiomics").split(".")[:2] != ["3", "1"]:
        raise RuntimeError("PyRadiomics 3.1 is required.")

    class AxialGLCM(glcm.RadiomicsGLCM):
        def getMCCFeatureValue(self):
            matrix = self.P_glcm
            coefficients = self.coefficients
            valid = np.isfinite(matrix[:, 0, 0, :])
            if valid.size and valid.all():
                return super().getMCCFeatureValue()

            values = np.full(matrix.shape[0], np.nan)
            try:
                for directions in np.unique(valid, axis=0):
                    if directions.any():
                        pixels = np.all(valid == directions, axis=1)
                        self.P_glcm = matrix[pixels][..., directions]
                        self.coefficients = dict(
                            coefficients,
                            px=coefficients["px"][pixels][..., directions],
                            py=coefficients["py"][pixels][..., directions],
                        )
                        values[pixels] = super().getMCCFeatureValue()
            finally:
                self.P_glcm = matrix
                self.coefficients = coefficients
            return values

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    window_size = 3
    kernel_radius = window_size // 2
    mask_array = np.pad(roi, kernel_radius)[np.newaxis, ...]
    image_array = np.pad(np.where(roi, plane, 0), kernel_radius)[np.newaxis, ...]
    image = sitk.GetImageFromArray(image_array)
    image.SetSpacing((*spacing, 1.0))
    mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    mask.CopyInformation(image)

    settings = dict(
        binWidth=32, kernelRadius=kernel_radius, maskedKernel=True,
        force2D=True, force2Ddimension=0, voxelBased=True, voxelBatch=64, initValue=np.nan,
    )
    first_order = (firstorder.RadiomicsFirstOrder,)
    texture = (
        AxialGLCM, glrlm.RadiomicsGLRLM, glszm.RadiomicsGLSZM,
        gldm.RadiomicsGLDM, ngtdm.RadiomicsNGTDM,
    )
    columns = []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.filterwarnings(
            "ignore", message=r"Mean of empty slice|invalid value encountered in (divide|sqrt)",
            category=RuntimeWarning, module=r"radiomics\..*",
        )
        for expected_count, feature_classes in ((18, first_order), (75, texture)):
            start = len(columns)
            for feature_class in feature_classes:
                maps = feature_class(image, mask, **settings).execute()
                columns.extend(sitk.GetArrayViewFromImage(maps[name])[mask_array] for name in sorted(maps))
            if len(columns) - start != expected_count:
                raise RuntimeError("Expected 93 radiomic features (18 first-order and 75 texture).")

    return np.column_stack(columns)


def zscore_features(features):
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    finite = np.isfinite(features)
    defined = finite.any(axis=0)
    normalized = np.zeros_like(features)
    if defined.any():
        values = np.where(finite[:, defined], features[:, defined], np.nan)
        scaled = StandardScaler().fit_transform(values)
        normalized[:, defined] = np.nan_to_num(scaled, nan=0.0)
    return normalized


def cluster_pixels(features, *, k_values, init, n_init, random_state):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score
    from threadpoolctl import threadpool_limits

    max_k = min(len(features) - 1, len(np.unique(features, axis=0)))
    best_score = -np.inf
    best_labels = None
    with threadpool_limits(limits=1):
        for k in k_values:
            if k > max_k:
                break
            labels = KMeans(
                n_clusters=k, init=init, n_init=n_init, random_state=random_state,
            ).fit_predict(features)
            if len(np.unique(labels)) != k:
                continue
            score = calinski_harabasz_score(features, labels)
            if score > best_score:
                best_score = score
                best_labels = labels

    if best_labels is None:
        raise ValueError("No valid k-means solution for the selected ROI.")
    return best_labels


def calculate_ith(image_path, mask_path):
    from ith_core import score_roi

    image, roi, spacing = select_axial_roi(read_image(image_path), read_image(mask_path))
    features = extract_features(image, roi, spacing)
    labels = cluster_pixels(
        zscore_features(features),
        k_values=range(2, 9),
        init="k-means++",
        n_init=50,
        random_state=20250107,
    )
    return score_roi(roi, labels)


def index_cases(directory, allow_subdirectories=False):
    cases = {}
    for path in sorted(directory.iterdir()):
        if allow_subdirectories and path.is_dir():
            patient_id = path.name
        else:
            suffix = next((s for s in IMAGE_SUFFIXES if path.name.lower().endswith(s)), None)
            if not path.is_file() or suffix is None:
                continue
            patient_id = path.name[:-len(suffix)]

        if patient_id in cases:
            raise ValueError(f"Multiple inputs for patient {patient_id} in {directory}")
        cases[patient_id] = path
    return cases


def run_batch(image_dir, mask_dir):
    images = index_cases(image_dir, allow_subdirectories=True)
    masks = index_cases(mask_dir)
    patient_ids = sorted(images.keys() & masks.keys())
    if not patient_ids:
        raise ValueError("No CT and mask pairs with matching patient IDs were found.")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("PatientID", "ITH_score"))
    failed = False
    for patient_id in patient_ids:
        try:
            score = calculate_ith(images[patient_id], masks[patient_id])
        except (OSError, ValueError, RuntimeError) as error:
            print(f"{patient_id}: {error}", file=sys.stderr)
            failed = True
        else:
            writer.writerow((patient_id, score))
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description="Calculate the axial CT ITH score with local ith_core.py.")
    parser.add_argument("image", type=Path, help="CT image file or DICOM series directory")
    parser.add_argument("mask", type=Path, help="Corresponding ROI mask file")
    parser.add_argument("--batch", action="store_true", help="Match patient IDs across two directories")
    args = parser.parse_args()

    try:
        if args.batch:
            return run_batch(args.image, args.mask)
        print(calculate_ith(args.image, args.mask))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
