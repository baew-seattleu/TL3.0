# import common libraries and set fixed values
import numpy as np
import pandas as pd
import pdb as pdb
from tqdm import tqdm
from pathlib import Path
from matplotlib import pyplot as plt

# SciPy libraries
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix

from cuml.model_selection import train_test_split

# import Keras libraries
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input, ReLU
from tensorflow.keras.activations import sigmoid
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras import regularizers
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras import backend as K

execution_path = "../../../"
execution_path = "/workspace/" #For Apptainer

import importlib.util

ROOT_DIR = "/content/gdrive/MyDrive/ResearchProject/BalancingAlgorithms" # For Google Colab
ROOT_DIR = Path(f"{execution_path}Common_Utils/BalancingAlgorithms/")

spec = importlib.util.spec_from_file_location("balance", f"{ROOT_DIR}/Balance.py")

balance_method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(balance_method)

# Configure TensorFlow for memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Memory growth enabled for {gpu}")
        except RuntimeError as e:
            print(f"Memory growth setting failed for {gpu}: {e}")

# CALLS THE AUGMENTATION FUNCTION TO BALANCE DATASET
def data_augmentation(
    augmentation_algo,
    train_dataset,
    classIndex,
    minorityLabel,
    printDebug=False,
):
    """
    Augments the given df via the given technique

    If we want other to be able to plug in their methods here, they need to be able to understand what
    is fed into their function call and what is returned.

    :param augmentation_algo: String name of technique to use
    :param train_dataset: df to be augmented. Has both the X and Y labels.
                        Complete dataset except only train split. Already dropped:
                        ["id", "date", "am_pef_org", "BMI", "sex", "age"]
    :param classIndex: Label of class with minority/majority split
    :param minorityLabel: Which y value of classIndex is the minority class
    :param printDebug: Passed to technique for debug printing
    :param upSampling: unused yet... further implementation TBD
    :return: Augmented data set. Same as train_dataset except has synthetic rows included. Should be balanced.
    """
    if augmentation_algo == "ADKNN":
        train_dataset = balance_method.ADKNN(
            train_dataset,
            classIndex=classIndex,
            minorityLabel=minorityLabel,
            printDebug=printDebug,
        )
    if augmentation_algo == "AutoEncoder_1":
        train_dataset = balance_method.generate_autoencoder(
            train_dataset,
            class_var=classIndex,
            minority_var=minorityLabel,
            printDebug=printDebug,
        )
    if augmentation_algo == "GammaSmoteBoost":
        train_dataset = balance_method.GammaSMOTEBoostCC(
            train_dataset,
            numIterations=5,
            printDebug=printDebug,
        )
    if augmentation_algo == "SDDSMOTEBoostCC":
        train_dataset = balance_method.SDDSMOTEBoostCC(
            train_dataset,
            printDebug=printDebug,
        )
    if augmentation_algo == "SMOTEBoostCC":
        train_dataset = balance_method.SMOTEBoostCC(
            train_dataset,
            numIterations=5,
            printDebug=printDebug,
        )
        print(f"augmented data size: {train_dataset.shape}")
    # <<-- PASTE OTHER ALGO CALLS BELOW CONDITIONALLY -->>

    print("~~~~~~~ value_counts: ~~~~~~~")
    print("SHOULD BE BALANCED NOW:\n", train_dataset[classIndex].value_counts())
    return train_dataset


def split_data(
    target,
    data,
    class_var,
    test_frac=0.2,
    transfer=False,
    balance=False,
    kfold_n_splits=3,
    augmentation_algo=None,
):
    # to hold dataset
    dataset = pd.DataFrame()
    if transfer == True:
        dataset = pd.concat([data[key].copy() for key in data.keys() if key != target])
    else:
        dataset = data[target].copy()
    X = dataset.drop([class_var], axis=1)
    # X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns.values)
    Y = dataset.loc[:, class_var:class_var]
    # pdb.set_trace();
    if transfer == True:
        X_train, X_test, Y_train, Y_test = train_test_split(
            X.to_numpy(), Y.to_numpy(), test_size=test_frac, shuffle=True
        )

        if balance == True:
            # create train dataset as DataFrame
            df_X_train = pd.DataFrame(X_train, columns=X.columns.values)
            df_Y_train = pd.DataFrame(Y_train, columns=Y.columns.values)
            train_dataset = df_X_train.join(df_Y_train)

            # train-upsampling (random copy of minority class)
            train_dataset = balance_method.ADKNN(
                train_dataset, classIndex=class_var, minorityLabel=0, printDebug=False
            )
            # convert train dataset into X_train and Y_train
            X_train = train_dataset.drop(class_var, axis=1).to_numpy()
            Y_train = train_dataset.loc[:, class_var:class_var].to_numpy()

        # Convert to float32 for GPU performance
        X_train = X_train.astype(np.float32)
        Y_train = Y_train.astype(np.float32)
        X_test = X_test.astype(np.float32)
        Y_test = Y_test.astype(np.float32)

        return X_train, X_test, Y_train, Y_test

    else:
        dataset_list = []
        kf = KFold(n_splits=kfold_n_splits, shuffle=True)
        for train_index, test_index in kf.split(X.to_numpy()):
            X_train, X_test = X.to_numpy()[train_index], X.to_numpy()[test_index]
            Y_train, Y_test = Y.to_numpy()[train_index], Y.to_numpy()[test_index]

            if balance == True:
                # create train dataset as DataFrame
                df_X_train = pd.DataFrame(X_train, columns=X.columns.values)
                df_Y_train = pd.DataFrame(Y_train, columns=Y.columns.values)
                train_dataset = df_X_train.join(df_Y_train)

                # Augment data
                train_dataset = data_augmentation(
                    augmentation_algo,
                    train_dataset,
                    classIndex=class_var,
                    minorityLabel=0,
                )

                # convert train dataset into X_train and Y_train
                X_train = train_dataset.drop(class_var, axis=1).to_numpy()
                Y_train = train_dataset.loc[:, class_var:class_var].to_numpy()

            # Convert to float32 for GPU performance
            X_train = X_train.astype(np.float32)
            Y_train = Y_train.astype(np.float32)
            X_test = X_test.astype(np.float32)
            Y_test = Y_test.astype(np.float32)

            dataset_list.append([X_train, X_test, Y_train, Y_test])
        return dataset_list


def split_data_gpu(
    target,
    data,
    class_var,
    test_frac=0.2,
    transfer=False,
    balance=False,
    kfold_n_splits=3,
    augmentation_algo=None,
):
    import cudf
    import cupy as cp
    from cuml.model_selection import train_test_split as cu_train_test_split

    # Get column names from the original data structure
    # Assuming last column is the class variable
    sample_data = data[list(data.keys())[0]]
    n_features = sample_data.shape[1] - 1  # Subtract 1 for class column

    # Create column names
    feature_columns = [f'feature_{i}' for i in range(n_features)]
    all_columns = feature_columns + [class_var]

    if transfer:
        # Concatenate data from all sources except target
        dataset_list = []
        for key in data.keys():
            if key != target:
                if isinstance(data[key], cp.ndarray):
                    # Convert CuPy array to cuDF DataFrame
                    df = cudf.DataFrame(data[key], columns=all_columns)
                    dataset_list.append(df)
                elif isinstance(data[key], cudf.DataFrame):
                    dataset_list.append(data[key].copy())
                else:
                    # Handle numpy arrays
                    df = cudf.DataFrame(data[key], columns=all_columns)
                    dataset_list.append(df)
        dataset = cudf.concat(dataset_list, ignore_index=True)
    else:
        # Handle single target data
        if isinstance(data[target], cp.ndarray):
            dataset = cudf.DataFrame(data[target], columns=all_columns)
        elif isinstance(data[target], cudf.DataFrame):
            dataset = data[target].copy()
        else:
            # Handle numpy arrays
            dataset = cudf.DataFrame(data[target], columns=all_columns)

    # Split features and target on GPU
    X = dataset.drop(columns=[class_var])
    Y = dataset[class_var]

    if transfer:
        # Single train-test split for transfer learning
        X_train, X_test, Y_train, Y_test = cu_train_test_split(
            X, Y, test_size=test_frac, shuffle=True, random_state=42
        )

        if balance:
            # Convert to pandas for balancing (Balance.py requires pandas)
            X_train_pd = X_train.to_pandas()
            Y_train_pd = Y_train.to_pandas()
            train_dataset = pd.concat([X_train_pd, Y_train_pd], axis=1)

            train_dataset = data_augmentation(
                augmentation_algo, train_dataset,
                classIndex=class_var, minorityLabel=0
            )

            # Convert back to GPU
            X_train = cudf.from_pandas(train_dataset.drop(class_var, axis=1))
            Y_train = cudf.from_pandas(train_dataset[class_var])

        # Convert to numpy arrays for model compatibility
        X_train = X_train.values.get()  # Convert to numpy
        X_test = X_test.values.get()
        Y_train = Y_train.values.get().reshape(-1, 1)
        Y_test = Y_test.values.get().reshape(-1, 1)

        X_train = X_train.astype('float32')
        X_test = X_test.astype('float32')
        Y_train = Y_train.astype('float32')
        Y_test = Y_test.astype('float32')

        return X_train, X_test, Y_train, Y_test
    else:
        # K-fold cross validation
        dataset_list = []
        n_samples = len(X)
        indices = cp.arange(n_samples)
        cp.random.shuffle(indices)

        fold_size = n_samples // kfold_n_splits

        for i in range(kfold_n_splits):
            start_idx = i * fold_size
            end_idx = (i + 1) * fold_size if i < kfold_n_splits - 1 else n_samples

            test_indices = indices[start_idx:end_idx]
            train_indices = cp.concatenate([indices[:start_idx], indices[end_idx:]])

            # Get CPU indices for iloc
            test_idx_cpu = test_indices.get()
            train_idx_cpu = train_indices.get()

            X_train = X.iloc[train_idx_cpu].reset_index(drop=True)
            X_test = X.iloc[test_idx_cpu].reset_index(drop=True)
            Y_train = Y.iloc[train_idx_cpu].reset_index(drop=True)
            Y_test = Y.iloc[test_idx_cpu].reset_index(drop=True)

            if balance:
                # Convert to pandas for balancing
                X_train_pd = X_train.to_pandas()
                Y_train_pd = Y_train.to_pandas()
                train_dataset = pd.concat([X_train_pd, Y_train_pd], axis=1)

                train_dataset = data_augmentation(
                    augmentation_algo, train_dataset,
                    classIndex=class_var, minorityLabel=0
                )

                # Convert back to GPU
                X_train = cudf.from_pandas(train_dataset.drop(class_var, axis=1))
                Y_train = cudf.from_pandas(train_dataset[class_var])

            # Convert to numpy arrays for model compatibility
            X_train_np = X_train.values.get()
            X_test_np = X_test.values.get()
            Y_train_np = Y_train.values.get().reshape(-1, 1)
            Y_test_np = Y_test.values.get().reshape(-1, 1)

            X_train_np = X_train_np.astype('float32')
            X_test_np = X_test_np.astype('float32')
            Y_train_np = Y_train_np.astype('float32')
            Y_test_np = Y_test_np.astype('float32')

            dataset_list.append([X_train_np, X_test_np, Y_train_np, Y_test_np])

        return dataset_list

# OLD - NOT USED - Formula was wrong
# def evaluate(y_hat_class, Y):  # Y = real value, Y_hat = expected
#     cm = np.array([[0, 0], [0, 0]])
#     if all(y_hat_class == Y.reshape(-1, 1)):
#         cm[0][0] += sum(y_hat_class == 0)
#         cm[1][1] += sum(y_hat_class == 1)
#     else:
#         cm = confusion_matrix(Y.reshape(-1, 1), y_hat_class)

#     # print("cm",cm)
#     # print("cm.ravel()",cm.ravel())
#     tn, fp, fn, tp = cm.ravel()
#     assert (tp + tn + fp + fn) != 0.0
#     # a = (tp + tn) / (tp + tn + fp + fn)                                       ## Removed - Accuracy
#     wa0 = (
#         (tn / (2 * (tn + fp))) if (tn + fp) != 0.0 else 0.0
#     )  ## Local Var - Weighted_Accuracy_class0
#     wa1 = (
#         (tp / (2 * (tp + fn))) if (tp + fn) != 0.0 else 0.0
#     )  ## Local Var - Weighted_Accuracy_class1
#     wa = wa0 + wa1  ## Weighted Accuracy
#     s = tp / (tp + fn) if (tp + fn) != 0.0 else 0.0  ## Specificity
#     p0 = tn / (tn + fn) if (tn + fn) != 0.0 else 0.0  ## Precision_class0
#     p1 = tp / (tp + fp) if (tp + fp) != 0.0 else 0.0  ## Precision_class1
#     r = tn / (tn + fp) if (tn + fp) != 0.0 else 0.0  ## Sensitivity/Recall
#     fscore0 = 2 * p0 * r / (p0 + r) if p0 + r != 0.0 else 0.0  ## F1_class0
#     fscore1 = 2 * p1 * s / (p1 + s) if p1 + s != 0.0 else 0.0  ## F1_class1
#     # d = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) != 0.0 else 0.0     ## Removed - Accuracy
#     j = tn / (tn + fp + fn) if (tn + fp + fn) != 0.0 else 0.0  ## Jaccard
#     tpr = tp / (fn + tp) if (fn + tp) != 0 else 0.0  ## Local Var - True Positive Rate
#     fpr = fp / (tn + fp) if (tn + fp) != 0 else 0.0  ## False Positive Rate
#     tnr = tn / (tn + fp) if (tn + fp) != 0 else 0.0  ## Local Var - True Negative Rate
#     fnr = fn / (fn + tp) if (fn + tp) != 0 else 0.0  ## False Negative Rate
#     fdr = fp / (tp + fp) if (tp + fp) != 0 else 0.0  ## False Discovery Rate
#     fo_rate = fn / (fn + tn) if (fn + tn) != 0 else 0.0  ## False Omission Rate
#     # Formula for AUC_Roc score without using function - https://stackoverflow.com/questions/50848163/manually-calculate-auc
#     auc_roc = (1 / 2) - (fpr / 2) + (tpr / 2)  ## auc_roc score
#     pavg = (p0 + p1) / 2.0  ## Precision_avg
#     f1avg = (fscore0 + fscore1) / 2.0  ## F1_avg
#     return (
#         np.array(
#             [
#                 wa,
#                 r,
#                 s,
#                 p0,
#                 p1,
#                 pavg,
#                 fscore0,
#                 fscore1,
#                 f1avg,
#                 auc_roc,
#                 fpr,
#                 fdr,
#                 fnr,
#                 fo_rate,
#                 j,
#             ]
#         ),
#         cm,
#     )

def evaluate(y_hat_class, Y):  # Y = real value, Y_hat = expected
    cm = np.zeros(
        (2, 2), dtype=int
    )  # Initialize the confusion matrix as a 2x2 matrix of zeros
    y_hat_class = y_hat_class.reshape(-1)  # Ensure y_hat_class is a 1D array

    # Calculate
    # True Positives (TP) - T0,
    # True Negatives (TN) - T1,
    # False Positives (FP) - F0,
    # False Negatives (FN) - F1

    for y_hat, y in zip(y_hat_class, Y):
        if y == 0:  # Actual class is 0 (positive)
            if y_hat == 0:
                cm[0, 0] += 1  # True Positive (TP)
            else:
                cm[0, 1] += 1  # False Negative (FN)
        elif y == 1:  # Actual class is 1 (negative)
            if y_hat == 1:
                cm[1, 1] += 1  # True Negative (TN)
            else:
                cm[1, 0] += 1  # False Positive (FP)
    # print("cm",cm)
    # print("cm.ravel()",cm.ravel())
    # tn, fp, fn, tp = cm.ravel()
    tp, fn, fp, tn = cm.ravel()
    assert (tp + tn + fp + fn) != 0.0
    # a = (tp + tn) / (tp + tn + fp + fn)                                       ## Removed - Accuracy

    wa1 = (
        (tn / (2 * (tn + fp))) if (tn + fp) != 0.0 else 0.0
    )  ## Local Var - Weighted_Accuracy_class1
    wa0 = (
        (tp / (2 * (tp + fn))) if (tp + fn) != 0.0 else 0.0
    )  ## Local Var - Weighted_Accuracy_class0
    wa = wa0 + wa1  ## Weighted Accuracy


    r = tp / (tp + fn) if (tp + fn) != 0.0 else 0.0  ## Sensitivity/Recall

    p1 = (
        tn / (tn + fn) if (tn + fn) != 0.0 else 0.0
    )  ## Precision_class0 # negative predictive value
    p0 = (
        tp / (tp + fp) if (tp + fp) != 0.0 else 0.0
    )  ## Precision_class1 # positive predictive value

    s = tn / (tn + fp) if (tn + fp) != 0.0 else 0.0  ## Specificity

    fscore0 = 2 * p0 * r / (p0 + r) if p0 + r != 0.0 else 0.0  ## F1_class0
    fscore1 = 2 * p1 * s / (p1 + s) if p1 + s != 0.0 else 0.0  ## F1_class1

    # d = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) != 0.0 else 0.0     ## Removed - Accuracy
    j = tp / (tp + fp + fn) if (tp + fp + fn) != 0.0 else 0.0  ## Jaccard
    tpr = (
        tp / (fn + tp) if (fn + tp) != 0 else 0.0

    )  ## True Positive Rate - Local Var
    fpr = fp / (tn + fp) if (tn + fp) != 0 else 0.0  ## False Positive Rate
    tnr = tn / (tn + fp) if (tn + fp) != 0 else 0.0  ## True Negative Rate
    fnr = fn / (fn + tp) if (fn + tp) != 0 else 0.0  ## False Negative Rate
    fdr = fp / (tp + fp) if (tp + fp) != 0 else 0.0  ## False Discovery Rate
    fo_rate = fn / (fn + tn) if (fn + tn) != 0 else 0.0  ## False Omission Rate
    # Formula for AUC_Roc score without using function - https://stackoverflow.com/questions/50848163/manually-calculate-auc
    auc_roc = (1 / 2) - (fpr / 2) + (tpr / 2)  ## auc_roc score
    pavg = (p0 + p1) / 2.0  ## Precision_avg
    f1avg = (fscore0 + fscore1) / 2.0  ## F1_avg
    return (
        np.array(
            [
                # tp,
                # fn,
                # fp,
                # tn,
                wa,
                r,
                s,
                p0,
                p1,
                pavg,
                fscore0,
                fscore1,
                f1avg,
                auc_roc,
                fpr,
                fdr,
                fnr,
                fo_rate,
                j,
            ]
        ),
        cm,
    )


def evaluate_gpu(y_pred, y_true, evaluation_metrics=None):
    """GPU-accelerated evaluation metrics calculation - Updated to match CPU version exactly"""
    import cupy as cp

    # Convert to cupy arrays for GPU computation
    if not isinstance(y_pred, cp.ndarray):
        if hasattr(y_pred, 'values'):  # cudf Series/DataFrame
            y_pred = cp.asarray(y_pred.values)
        else:
            y_pred = cp.asarray(y_pred)

    if not isinstance(y_true, cp.ndarray):
        if hasattr(y_true, 'values'):
            y_true = cp.asarray(y_true.values)
        else:
            y_true = cp.asarray(y_true)

    # Flatten arrays
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()

    # Calculate confusion matrix components on GPU
    TP = cp.sum((y_pred == 0) & (y_true == 0))  # True Positive (class 0 is positive)
    TN = cp.sum((y_pred == 1) & (y_true == 1))  # True Negative (class 1 is negative)
    FP = cp.sum((y_pred == 0) & (y_true == 1))  # False Positive
    FN = cp.sum((y_pred == 1) & (y_true == 0))  # False Negative

    # Calculate all metrics on GPU - matching CPU formulas exactly
    total = TP + TN + FP + FN

    # Weighted Accuracy - matching CPU formula exactly
    wa1 = (TN / (2 * (TN + FP))) if (TN + FP) != 0 else 0.0  # Weighted_Accuracy_class1
    wa0 = (TP / (2 * (TP + FN))) if (TP + FN) != 0 else 0.0  # Weighted_Accuracy_class0
    wa = wa0 + wa1  # Final weighted accuracy

    # Sensitivity/Recall (matches CPU 'r')
    r = TP / (TP + FN) if (TP + FN) != 0 else 0.0

    # Specificity (matches CPU 's')
    s = TN / (TN + FP) if (TN + FP) != 0 else 0.0

    # Precision - matching CPU order and naming
    p0 = TP / (TP + FP) if (TP + FP) != 0 else 0.0  # Precision_class1 (positive predictive value)
    p1 = TN / (TN + FN) if (TN + FN) != 0 else 0.0  # Precision_class0 (negative predictive value)
    pavg = (p0 + p1) / 2.0  # Precision_avg

    # F1 scores - matching CPU formulas
    fscore0 = 2 * p0 * r / (p0 + r) if (p0 + r) != 0 else 0.0  # F1_class0
    fscore1 = 2 * p1 * s / (p1 + s) if (p1 + s) != 0 else 0.0  # F1_class1
    f1avg = (fscore0 + fscore1) / 2.0  # F1_avg

    # Additional metrics - matching CPU formulas exactly
    tpr = TP / (FN + TP) if (FN + TP) != 0 else 0.0  # True Positive Rate
    fpr = FP / (TN + FP) if (TN + FP) != 0 else 0.0  # False Positive Rate
    tnr = TN / (TN + FP) if (TN + FP) != 0 else 0.0  # True Negative Rate
    fnr = FN / (FN + TP) if (FN + TP) != 0 else 0.0  # False Negative Rate
    fdr = FP / (TP + FP) if (TP + FP) != 0 else 0.0  # False Discovery Rate
    fo_rate = FN / (FN + TN) if (FN + TN) != 0 else 0.0  # False Omission Rate

    # AUC-ROC - matching CPU formula exactly
    auc_roc = (1 / 2) - (fpr / 2) + (tpr / 2)

    # Jaccard index - matching CPU formula
    j = TP / (TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

    # Convert results back to CPU and return in EXACT same order as CPU version
    results = [
        float(wa.get() if hasattr(wa, 'get') else wa),           # wa
        float(r.get() if hasattr(r, 'get') else r),             # r (sensitivity)
        float(s.get() if hasattr(s, 'get') else s),             # s (specificity)
        float(p0.get() if hasattr(p0, 'get') else p0),          # p0 (precision_class1)
        float(p1.get() if hasattr(p1, 'get') else p1),          # p1 (precision_class0)
        float(pavg.get() if hasattr(pavg, 'get') else pavg),    # pavg
        float(fscore0.get() if hasattr(fscore0, 'get') else fscore0),  # fscore0
        float(fscore1.get() if hasattr(fscore1, 'get') else fscore1),  # fscore1
        float(f1avg.get() if hasattr(f1avg, 'get') else f1avg), # f1avg
        float(auc_roc.get() if hasattr(auc_roc, 'get') else auc_roc),  # auc_roc
        float(fpr.get() if hasattr(fpr, 'get') else fpr),       # fpr
        float(fdr.get() if hasattr(fdr, 'get') else fdr),       # fdr
        float(fnr.get() if hasattr(fnr, 'get') else fnr),       # fnr
        float(fo_rate.get() if hasattr(fo_rate, 'get') else fo_rate),  # fo_rate
        float(j.get() if hasattr(j, 'get') else j)              # j (jaccard)
    ]

    # Confusion matrix - matching CPU structure exactly: [[TP, FN], [FP, TN]]
    confusion_matrix = cp.array([[TP, FN], [FP, TN]])

    return cp.array(results), confusion_matrix.get()


def process_model_gpu(target_id, TL_Model_filename, TL_Model_filepath, Model_Type, dataset_list):
    model_logger = setup_logger(f"model_logger_{target_id}_{Model_Type}", f"model_{target_id}_{Model_Type}.log")

    try:
        model_logger.info(f"Loading model: {TL_Model_filename}")

        # Ensure model path is valid
        model_filepath = os.path.abspath(TL_Model_filepath)
        if not os.path.exists(model_filepath):
            model_logger.error(f"Model file not found: {model_filepath}")
            return None, None

        # Configure GPU for this process
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                model_logger.info("GPU memory growth enabled")
            except RuntimeError as e:
                model_logger.warning(f"GPU memory growth config failed: {e}")

        # CRITICAL FIX: Enable numpy behavior for TensorFlow
        try:
            tf.experimental.numpy.experimental_enable_numpy_behavior()
            model_logger.info("TensorFlow numpy behavior enabled")
        except Exception as e:
            model_logger.warning(f"Could not enable TensorFlow numpy behavior: {e}")

        # Load model with explicit GPU placement
        with tf.device("/GPU:0"):
            model = load_model(model_filepath, compile=False)
            tl_model_for_base = Model(inputs=model.input, outputs=model.layers[-2].output)

        model_logger.info(f"Model loaded successfully: {target_id} - {Model_Type} - {TL_Model_filename}")

        # Initialize result containers
        kfold_evaluation_results_list = []
        kfold_confusion_matrix_list = []

        # Process each data split
        for i in range(number_of_splits):
            model_logger.info(f"Processing split {i+1}/{number_of_splits}")
            X_train, X_test, Y_train, Y_test = dataset_list[i]

            # Convert data types for GPU
            X_train = X_train.astype(np.float32)
            X_test = X_test.astype(np.float32)
            Y_train = Y_train.astype(np.float32)
            Y_test = Y_test.astype(np.float32)

            num_samples = X_train.shape[0]
            model_logger.info(f"Processing {num_samples} training samples with batch size {BATCH_SIZE}")

            # STEP 1: Extract features from training data using TensorFlow model
            model_logger.info("Extracting features from training data using extract_features_batch_gpu")
            with tf.device("/GPU:0"):
                feature_extractor = extract_features_batch_gpu(
                    tl_model_for_base, X_train, batch_size=BATCH_SIZE
                )

                # CRITICAL FIX: Proper tensor handling with explicit conversion
                if isinstance(feature_extractor, tf.Tensor):
                    feature_extractor_reshaped = tf.reshape(feature_extractor, [feature_extractor.shape[0], -1])
                    X_train_for_base = feature_extractor_reshaped.numpy()
                elif hasattr(feature_extractor, 'get'):  # CuPy array
                    feature_extractor_reshaped = feature_extractor.reshape(feature_extractor.shape[0], -1)
                    X_train_for_base = feature_extractor_reshaped.get()
                else:
                    # If already numpy, use numpy reshape
                    X_train_for_base = feature_extractor.reshape(feature_extractor.shape[0], -1)

            # Clean up intermediate variables
            del feature_extractor
            if 'feature_extractor_reshaped' in locals():
                del feature_extractor_reshaped
            gc.collect()
            tf.keras.backend.clear_session()

            # Log memory usage
            try:
                process = psutil.Process(os.getpid())
                memory_info = process.memory_info()
                model_logger.info(f"Memory after feature extraction: {memory_info.rss / (1024 * 1024):.2f} MB")
            except:
                pass

            # STEP 2: Convert to cuDF for GPU-accelerated ML training
            model_logger.info("Converting training data to cuDF format")
            try:
                # Convert to cuDF DataFrame for GPU processing
                X_train_gpu = cudf.DataFrame(X_train_for_base)
                Y_train_gpu = cudf.Series(Y_train.ravel())
                model_logger.info(f"Successfully converted to cuDF - X shape: {X_train_gpu.shape}, Y shape: {Y_train_gpu.shape}")
                using_cudf = True
            except Exception as e:
                model_logger.warning(f"cuDF conversion failed: {e}. Using numpy arrays instead.")
                # Fallback to numpy arrays if cuDF conversion fails
                X_train_gpu = X_train_for_base
                Y_train_gpu = Y_train.ravel()
                using_cudf = False

            # STEP 3: Train GPU-accelerated classifier
            model_logger.info(f"Training {Model_Type} classifier on GPU")
            classifier_model = None

            if Model_Type == "NaiveBayes":
                model_logger.info("Setting up GPU Naive Bayes")
                try:
                    classifier_model = cuGaussianNB()
                    classifier_model.fit(X_train_gpu, Y_train_gpu)
                    model_logger.info("GPU Naive Bayes training successful")
                except Exception as e:
                    model_logger.error(f"GPU Naive Bayes training failed: {e}")
                    return None, None

            elif Model_Type == "DecisionTree":
                model_logger.info("Setting up GPU Random Forest (as alternative to Decision Tree)")
                try:
                    # cuML has RandomForest but not DecisionTree, RF with n_estimators=1 is similar
                    classifier_model = RandomForestClassifier(
                        n_estimators=1,
                        max_depth=10,
                        random_state=42
                    )
                    classifier_model.fit(X_train_gpu, Y_train_gpu)
                    model_logger.info("GPU Random Forest training successful")
                except Exception as e:
                    model_logger.error(f"GPU Random Forest training failed: {e}")
                    return None, None

            elif Model_Type == "LogisticRegression":
                model_logger.info("Setting up GPU Logistic Regression")
                best_model = None

                # Manual parameter search for cuML
                for C in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
                    for penalty in ['l1', 'l2']:
                        try:
                            temp_model = cuLogisticRegression(
                                penalty=penalty,
                                C=C,
                                max_iter=1000
                            )
                            temp_model.fit(X_train_gpu, Y_train_gpu)
                            best_model = temp_model
                            model_logger.info(f"Successful training with C={C}, penalty={penalty}")
                            break
                        except Exception as e:
                            model_logger.debug(f"Failed with C={C}, penalty={penalty}: {e}")
                            continue
                    if best_model:
                        break

                classifier_model = best_model
                if classifier_model is None:
                    model_logger.warning("All LogisticRegression parameters failed, using default")
                    try:
                        classifier_model = cuLogisticRegression()
                        classifier_model.fit(X_train_gpu, Y_train_gpu)
                    except Exception as e:
                        model_logger.error(f"Default LogisticRegression training failed: {e}")
                        return None, None

            elif Model_Type == "K-NN":
                model_logger.info("Setting up GPU KNN")
                best_model = None

                for n_neighbors in [3, 5, 7, 9, 11]:
                    for metric in ['euclidean', 'manhattan']:
                        try:
                            temp_model = cuKNeighborsClassifier(
                                n_neighbors=n_neighbors,
                                metric=metric
                            )
                            temp_model.fit(X_train_gpu, Y_train_gpu)
                            best_model = temp_model
                            model_logger.info(f"Successful training with n_neighbors={n_neighbors}, metric={metric}")
                            break
                        except Exception as e:
                            model_logger.debug(f"Failed with n_neighbors={n_neighbors}, metric={metric}: {e}")
                            continue
                    if best_model:
                        break

                classifier_model = best_model
                if classifier_model is None:
                    model_logger.warning("All KNN parameters failed, using default")
                    try:
                        classifier_model = cuKNeighborsClassifier(n_neighbors=5)
                        classifier_model.fit(X_train_gpu, Y_train_gpu)
                    except Exception as e:
                        model_logger.error(f"Default KNN training failed: {e}")
                        return None, None

            elif Model_Type == "SVM":
                model_logger.info("Setting up GPU SVM")
                try:
                    classifier_model = cuSVC(
                        kernel='rbf',
                        C=1.0,
                        gamma='scale'
                    )
                    classifier_model.fit(X_train_gpu, Y_train_gpu)
                    model_logger.info("GPU SVM with RBF kernel training successful")
                except Exception as e:
                    model_logger.warning(f"GPU SVM with RBF failed: {e}. Trying with linear kernel.")
                    try:
                        classifier_model = cuSVC(
                            kernel='linear',
                            C=1.0
                        )
                        classifier_model.fit(X_train_gpu, Y_train_gpu)
                        model_logger.info("GPU SVM with linear kernel training successful")
                    except Exception as e:
                        model_logger.error(f"GPU SVM training completely failed: {e}")
                        return None, None

            # STEP 4: Extract features from test data
            model_logger.info("Processing test data")
            with tf.device("/GPU:0"):
                X_test_feature_extractor = extract_features_batch_gpu(
                    tl_model_for_base, X_test, batch_size=BATCH_SIZE
                )

                # CRITICAL FIX: Proper tensor handling for test data
                if isinstance(X_test_feature_extractor, tf.Tensor):
                    X_test_feature_reshaped = tf.reshape(X_test_feature_extractor, [X_test_feature_extractor.shape[0], -1])
                    X_test_feature = X_test_feature_reshaped.numpy()
                elif hasattr(X_test_feature_extractor, 'get'):  # CuPy array
                    X_test_feature_reshaped = X_test_feature_extractor.reshape(X_test_feature_extractor.shape[0], -1)
                    X_test_feature = X_test_feature_reshaped.get()
                else:
                    X_test_feature = X_test_feature_extractor.reshape(X_test_feature_extractor.shape[0], -1)

            # Convert test features to cuDF if classifier was trained with cuDF
            if using_cudf:
                try:
                    X_test_feature_gpu = cudf.DataFrame(X_test_feature)
                except Exception as e:
                    model_logger.warning(f"Test data cuDF conversion failed: {e}")
                    X_test_feature_gpu = X_test_feature
            else:
                X_test_feature_gpu = X_test_feature

            # STEP 5: Make predictions
            model_logger.info("Making predictions and evaluating model")
            try:
                y_test_prediction = classifier_model.predict(X_test_feature_gpu)

                # CRITICAL FIX: Convert back to numpy if needed for evaluation
                if hasattr(y_test_prediction, 'to_pandas'):
                    y_test_prediction = y_test_prediction.to_pandas().values
                elif hasattr(y_test_prediction, 'values'):
                    y_test_prediction = y_test_prediction.values
                elif hasattr(y_test_prediction, 'get'):  # cupy array
                    y_test_prediction = y_test_prediction.get()

                # Ensure predictions are properly shaped numpy array
                y_test_prediction = np.asarray(y_test_prediction).flatten()
                model_logger.info(f"Predictions shape: {y_test_prediction.shape}, dtype: {y_test_prediction.dtype}")

            except Exception as e:
                model_logger.error(f"Prediction failed: {e}")
                return None, None

            # STEP 6: Evaluate results using the corrected GPU evaluation function
            try:
                TL_Base_results, c_matrix = evaluate_gpu_fixed(
                    y_test_prediction.reshape(-1, 1),
                    Y_test,
                )

                # CRITICAL FIX: Ensure all results are scalar values
                if hasattr(TL_Base_results, 'get'):  # CuPy array
                    TL_Base_results = TL_Base_results.get()
                elif isinstance(TL_Base_results, tf.Tensor):
                    TL_Base_results = TL_Base_results.numpy()

                # Convert each element to scalar if needed
                scalar_results = []
                for val in TL_Base_results:
                    if isinstance(val, (np.ndarray, list)):
                        if len(val) == 1:
                            scalar_results.append(float(val[0]))
                        else:
                            scalar_results.append(float(np.mean(val)))
                    else:
                        scalar_results.append(float(val))

                TL_Base_results = scalar_results

            except Exception as e:
                model_logger.error(f"Evaluation failed: {e}")
                return None, None

            # Log results
            try:
                results_dict = dict(zip(EVALUATION_METRICS, TL_Base_results))
                model_logger.info(f"Split {i+1} evaluation results: {results_dict}")
                model_logger.info(f"Split {i+1} confusion matrix: {c_matrix}")
            except Exception as e:
                model_logger.warning(f"Failed to log results: {e}")

            # Store results
            kfold_evaluation_results_list.append(TL_Base_results)
            kfold_confusion_matrix_list.append(c_matrix)

            # STEP 7: Clean up memory (both TensorFlow and cuML)
            tf.keras.backend.clear_session()

            # Clean up cuML/cuDF memory
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except:
                pass

            gc.collect()
            try:
                log_system_resources()
            except:
                pass

        # Calculate average results with proper error handling
        version_tag = f"{TL_Model_filename[:-6]}_{Model_Type}"

        try:
            # CRITICAL FIX: Additional validation before DataFrame creation
            cleaned_results = []
            for result_row in kfold_evaluation_results_list:
                if len(result_row) != len(EVALUATION_METRICS):
                    model_logger.error(f"Result row length {len(result_row)} doesn't match metrics length {len(EVALUATION_METRICS)}")
                    return None, None

                cleaned_row = []
                for val in result_row:
                    if isinstance(val, (np.ndarray, list)):
                        if len(val) == 1:
                            cleaned_row.append(float(val[0]))
                        elif len(val) > 1:
                            cleaned_row.append(float(np.mean(val)))
                        else:
                            cleaned_row.append(0.0)
                    elif np.isscalar(val):
                        cleaned_row.append(float(val))
                    else:
                        model_logger.warning(f"Unexpected value type: {type(val)}, value: {val}")
                        cleaned_row.append(0.0)

                cleaned_results.append(cleaned_row)

            # Create DataFrame with cleaned results
            results_df = pd.DataFrame(cleaned_results, columns=EVALUATION_METRICS)
            avg_results = results_df.mean().values.reshape(1, 15)
            avg_results_df = pd.DataFrame(avg_results, columns=EVALUATION_METRICS)
            avg_results_df.index = [version_tag]

            model_logger.info(f"Completed processing for {version_tag}")
            return version_tag, avg_results_df

        except Exception as e:
            model_logger.error(f"Error calculating average results: {e}")
            return None, None

    except Exception as e:
        error_msg = f"Error processing {TL_Model_filename}: {str(e)}\n{traceback.format_exc()}"
        model_logger.error(error_msg)
        # Also log to error_logger if it exists
        try:
            error_logger.error(error_msg)
        except:
            pass
        return None, None


# CRITICAL FIX: Add the corrected GPU evaluation function
def evaluate_gpu_fixed(y_pred, y_true):
    """GPU-accelerated evaluation metrics calculation - Fixed to return scalars"""
    import cupy as cp

    # Convert to cupy arrays for GPU computation
    if not isinstance(y_pred, cp.ndarray):
        if hasattr(y_pred, 'values'):  # cudf Series/DataFrame
            y_pred = cp.asarray(y_pred.values)
        else:
            y_pred = cp.asarray(y_pred)

    if not isinstance(y_true, cp.ndarray):
        if hasattr(y_true, 'values'):
            y_true = cp.asarray(y_true.values)
        else:
            y_true = cp.asarray(y_true)

    # Flatten arrays
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()

    # Calculate confusion matrix components on GPU
    TP = cp.sum((y_pred == 0) & (y_true == 0))  # True Positive (class 0 is positive)
    TN = cp.sum((y_pred == 1) & (y_true == 1))  # True Negative (class 1 is negative)
    FP = cp.sum((y_pred == 0) & (y_true == 1))  # False Positive
    FN = cp.sum((y_pred == 1) & (y_true == 0))  # False Negative

    # Convert to CPU scalars immediately to avoid array issues
    TP = float(TP.get())
    TN = float(TN.get())
    FP = float(FP.get())
    FN = float(FN.get())

    # Calculate all metrics - ensuring all results are scalars
    total = TP + TN + FP + FN

    if total == 0:
        # Edge case: no predictions
        return [0.0] * 15, np.array([[0, 0], [0, 0]])

    # Weighted Accuracy
    wa1 = (TN / (2 * (TN + FP))) if (TN + FP) != 0 else 0.0
    wa0 = (TP / (2 * (TP + FN))) if (TP + FN) != 0 else 0.0
    wa = wa0 + wa1

    # Sensitivity/Recall
    r = TP / (TP + FN) if (TP + FN) != 0 else 0.0

    # Specificity
    s = TN / (TN + FP) if (TN + FP) != 0 else 0.0

    # Precision
    p0 = TP / (TP + FP) if (TP + FP) != 0 else 0.0  # Precision_class1
    p1 = TN / (TN + FN) if (TN + FN) != 0 else 0.0  # Precision_class0
    pavg = (p0 + p1) / 2.0

    # F1 scores
    fscore0 = 2 * p0 * r / (p0 + r) if (p0 + r) != 0 else 0.0
    fscore1 = 2 * p1 * s / (p1 + s) if (p1 + s) != 0 else 0.0
    f1avg = (fscore0 + fscore1) / 2.0

    # Additional metrics
    tpr = TP / (FN + TP) if (FN + TP) != 0 else 0.0
    fpr = FP / (TN + FP) if (TN + FP) != 0 else 0.0
    tnr = TN / (TN + FP) if (TN + FP) != 0 else 0.0
    fnr = FN / (FN + TP) if (FN + TP) != 0 else 0.0
    fdr = FP / (TP + FP) if (TP + FP) != 0 else 0.0
    fo_rate = FN / (FN + TN) if (FN + TN) != 0 else 0.0

    # AUC-ROC
    auc_roc = (1 / 2) - (fpr / 2) + (tpr / 2)

    # Jaccard index
    j = TP / (TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

    # Return results as list of scalars (not arrays)
    results = [
        float(wa),      # Weighted Accuracy
        float(r),       # Sensitivity/Recall
        float(s),       # Specificity
        float(p0),      # Precision_class0
        float(p1),      # Precision_class1
        float(pavg),    # Precision_avg
        float(fscore0), # F1_class0
        float(fscore1), # F1_class1
        float(f1avg),   # F1_avg
        float(auc_roc), # auc_roc_score
        float(fpr),     # False_Positive_Rate
        float(fdr),     # False_Discovery_Rate
        float(fnr),     # False_Negative_Rate
        float(fo_rate), # False_Omission_Rate
        float(j)        # Jaccard
    ]

    # Confusion matrix as numpy array
    confusion_matrix = np.array([[TP, FN], [FP, TN]], dtype=int)

    return results, confusion_matrix


def save_confusion_matrix(cms, filename):
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(20, 5))
    plt.draw()
    for i in range(len(cms)):
        cm = cms[i]
        cax = axs[i].matshow(cm, cmap="Blues", interpolation="nearest")
        axs[i].set_title(f"Confusion Matrix Round #{i + 1}", fontsize="xx-large")
        axs[i].set_xlabel("Predicted", fontsize="xx-large")
        axs[i].set_ylabel("True", fontsize="xx-large")
        axs[i].set_xticks([0, 1])
        axs[i].set_xticklabels(["0", "1"], fontsize="xx-large")
        axs[i].set_yticks([0, 1])
        axs[i].set_yticklabels(["0", "1"], fontsize="xx-large")
        axs[i].xaxis.set_ticks_position("bottom")
        for (ii, jj), z in np.ndenumerate(cm):
            axs[i].text(
                jj,
                ii,
                "{:0.1f}".format(z),
                bbox=dict(facecolor="white", edgecolor="0.3"),
                ha="center",
                va="center",
                fontsize="xx-large",
            )
    plt.draw()
    fig.savefig(filename + ".png", bbox_inches="tight")
    plt.close(fig)
    plt.close()

# Add a utility function for feature extraction with GPU
# def extract_features_batch(model, X, batch_size=16384):
#     """
#     Extract features using model in batches to avoid OOM errors
#     Optimized for GPU processing with larger batch sizes
#     """
#     num_samples = X.shape[0]
#     num_batches = (num_samples + batch_size - 1) // batch_size
#     features = []
#
#     # Create TensorFlow dataset for efficient GPU transfer
#     dataset = tf.data.Dataset.from_tensor_slices(X)
#     dataset = dataset.batch(batch_size)
#     dataset = dataset.prefetch(tf.data.AUTOTUNE)  # Prefetch for GPU efficiency
#
#     for i, batch_X in enumerate(dataset):
#         with tf.device('/GPU:0'):  # Explicitly place on GPU
#         # Use model.predict with appropriate batch_size for A100
#             batch_features = model.predict(
#                 batch_X,
#                 batch_size=min(2048, batch_X.shape[0]),  # Adjust based on batch size
#                 verbose=0
#             )
#             features.append(batch_features)
#
# #        # Add periodic memory cleanup for long-running jobs
# #        if i % 5 == 0:
# #            tf.keras.backend.clear_session()
# #
# #    return np.vstack(features)
#         # Manage GPU memory by periodically clearing the session
#         if (i + 1) % 5 == 0:
#             tf.keras.backend.clear_session()
#             gc.collect()
#
#     # Concatenate results
#     return tf.concat(features, axis=0).numpy()
#


def extract_features_batch_gpu(model, X_batch, batch_size=32):
    """GPU-optimized feature extraction with memory management"""
    import cupy as cp

    num_samples = X_batch.shape[0]
    features_list = []

    # Process in batches to avoid GPU memory issues
    for i in range(0, num_samples, batch_size):
        end_idx = min(i + batch_size, num_samples)

        # Get batch and ensure it's on GPU
        batch = X_batch[i:end_idx]

        # Convert cupy to tensorflow if needed
        if hasattr(batch, 'get'):  # cupy array
            batch = tf.convert_to_tensor(batch.get())
        elif not isinstance(batch, tf.Tensor):
            batch = tf.convert_to_tensor(batch)

        with tf.device('/GPU:0'):
            # Extract features
            batch_features = model(batch, training=False)

            # Keep on GPU if possible
            features_list.append(batch_features)

    # Concatenate all features
    if features_list:
        all_features = tf.concat(features_list, axis=0)
        return all_features
    else:
        return tf.constant([])


# Update the test function for better GPU utilization
def test(X_test, Y_test):
    BATCH_SIZE = 16384  # Increased from 8192

    # Wrap data in TensorFlow Dataset for optimal GPU utilization
    dataset = tf.data.Dataset.from_tensor_slices(X_test)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    # Process in batches on GPU
    with tf.device('/GPU:0'):
        y_hat_chunks = []
        for batch_X in dataset:
            batch_y_hat = predict(batch_X.numpy())
            y_hat_chunks.append(batch_y_hat)

    # Combine results
    y_hat = np.vstack(y_hat_chunks)
    y_hat_class = (y_hat + 0.5).astype(int)

    return evaluate(y_hat_class, Y_test)