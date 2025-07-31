import os


def get_class_names(data_dir):
    """
    Returns a sorted list of class names from the subfolders of a dataset directory.

    Args:
        data_dir (str): Path to the train or dataset root directory.

    Returns:
        list[str]: Sorted list of class names.
    """
    class_names = [folder for folder in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, folder))]
    class_names.sort()  # Optional: ensures consistent order
    return class_names
