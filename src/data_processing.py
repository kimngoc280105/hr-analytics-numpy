"""
Data Processing Module
Functions for loading, cleaning, and preprocessing data
"""

import numpy as np


# ============================================================================
# PART 1: DATA LOADING
# ============================================================================

def load_csv_with_numpy(file_path, delimiter=','):
    """
    Load CSV file using pure NumPy
    
    Parameters:
    -----------
    file_path : str
        Path to CSV file
    delimiter : str
        Delimiter character (default: ',')
    
    Returns:
    --------
    data : numpy array
        Data array (excluding header)
    headers : list
        List of column names
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    headers = lines[0].strip().split(delimiter)
    data_lines = [line.strip().split(delimiter) for line in lines[1:]]
    data = np.array(data_lines, dtype=object)
    
    return data, headers


def get_column_by_name(data, headers, column_name):
    """
    Get a specific column by its name
    
    Parameters:
    -----------
    data : numpy array
        Data array
    headers : list
        List of column names
    column_name : str
        Name of the column to extract
    
    Returns:
    --------
    column : numpy array
        The requested column
    """
    if column_name not in headers:
        raise ValueError(f"Column '{column_name}' not found!")
    
    col_idx = headers.index(column_name)
    return data[:, col_idx]


def identify_column_types(data, headers):
    """
    Identify which columns are numerical and which are categorical
    
    Parameters:
    -----------
    data : numpy array
        Data array
    headers : list
        List of column names
    
    Returns:
    --------
    numerical_cols : list
        List of numerical column names
    categorical_cols : list
        List of categorical column names
    """
    numerical_cols = []
    categorical_cols = []
    
    for i, header in enumerate(headers):
        col = data[:, i]
        non_missing = col[(col != '') & (col != 'nan') & (col != 'None')]
        
        if len(non_missing) == 0:
            categorical_cols.append(header)
            continue
        
        try:
            sample = non_missing[:min(100, len(non_missing))]
            _ = np.array(sample, dtype=float)
            numerical_cols.append(header)
        except (ValueError, TypeError):
            categorical_cols.append(header)
    
    return numerical_cols, categorical_cols


# ============================================================================
# PART 2: MISSING VALUES HANDLING
# ============================================================================

def get_mode(arr):
    """
    Get mode (most frequent value) of array, excluding empty strings
    
    Parameters:
    -----------
    arr : numpy array
        Input array
    
    Returns:
    --------
    mode : str or float
        Most frequent value
    """
    arr_clean = arr[(arr != '') & (arr != 'nan') & (arr != 'None')]
    
    if len(arr_clean) == 0:
        return ''
    
    unique_vals, counts = np.unique(arr_clean, return_counts=True)
    mode_idx = np.argmax(counts)
    return unique_vals[mode_idx]


def get_median_numerical(arr):
    """
    Get median of numerical array, excluding missing values
    
    Parameters:
    -----------
    arr : numpy array
        Input array
    
    Returns:
    --------
    median : float
        Median value
    """
    arr_clean = arr[(arr != '') & (arr != 'nan') & (arr != 'None')]
    
    if len(arr_clean) == 0:
        return 0.0
    
    try:
        arr_numeric = arr_clean.astype(float)
        return np.median(arr_numeric)
    except:
        return 0.0


def get_mean_numerical(arr):
    """
    Get mean of numerical array, excluding missing values
    
    Parameters:
    -----------
    arr : numpy array
        Input array
    
    Returns:
    --------
    mean : float
        Mean value
    """
    arr_clean = arr[(arr != '') & (arr != 'nan') & (arr != 'None')]
    
    if len(arr_clean) == 0:
        return 0.0
    
    try:
        arr_numeric = arr_clean.astype(float)
        return np.mean(arr_numeric)
    except:
        return 0.0


def fill_missing_with_value(col, fill_value):
    """
    Fill missing values in column with specified value
    
    Parameters:
    -----------
    col : numpy array
        Column to fill
    fill_value : str or float
        Value to fill missing entries
    
    Returns:
    --------
    col_filled : numpy array
        Column with missing values filled
    """
    col_filled = col.copy()
    missing_mask = (col_filled == '') | (col_filled == 'nan') | (col_filled == 'None')
    col_filled[missing_mask] = str(fill_value)
    return col_filled


# ============================================================================
# PART 3: OUTLIER DETECTION & TREATMENT
# ============================================================================

def detect_outliers_iqr(arr, multiplier=1.5):
    """
    Detect outliers using IQR method
    
    Parameters:
    -----------
    arr : numpy array
        Numerical array
    multiplier : float
        IQR multiplier (default: 1.5)
        - 1.5: Standard outlier detection
        - 3.0: Extreme outlier detection
    
    Returns:
    --------
    outlier_mask : numpy array (boolean)
        True for outliers, False for normal values
    lower_bound : float
        Lower boundary
    upper_bound : float
        Upper boundary
    """
    Q1 = np.percentile(arr, 25)
    Q3 = np.percentile(arr, 75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outlier_mask = (arr < lower_bound) | (arr > upper_bound)
    
    return outlier_mask, lower_bound, upper_bound


def detect_outliers_zscore(arr, threshold=3):
    """
    Detect outliers using Z-score method
    
    Parameters:
    -----------
    arr : numpy array
        Numerical array
    threshold : float
        Z-score threshold (default: 3)
        - 3: Standard (99.7% confidence)
        - 2: More sensitive (95% confidence)
    
    Returns:
    --------
    outlier_mask : numpy array (boolean)
        True for outliers, False for normal values
    z_scores : numpy array
        Z-scores for all values
    """
    mean = np.mean(arr)
    std = np.std(arr)
    
    if std == 0:
        return np.zeros(len(arr), dtype=bool), np.zeros(len(arr))
    
    z_scores = np.abs((arr - mean) / std)
    outlier_mask = z_scores > threshold
    
    return outlier_mask, z_scores


def cap_outliers(arr, lower_bound, upper_bound):
    """
    Cap outliers at boundaries (Winsorization)
    
    Parameters:
    -----------
    arr : numpy array
        Input array
    lower_bound : float
        Lower boundary
    upper_bound : float
        Upper boundary
    
    Returns:
    --------
    arr_capped : numpy array
        Array with outliers capped
    """
    arr_capped = arr.copy()
    arr_capped[arr_capped < lower_bound] = lower_bound
    arr_capped[arr_capped > upper_bound] = upper_bound
    return arr_capped


# ============================================================================
# PART 4: ENCODING
# ============================================================================

def label_encode(col, mapping=None):
    """
    Label encode a categorical column
    
    Parameters:
    -----------
    col : numpy array
        Column to encode
    mapping : dict (optional)
        Predefined mapping {value: code}
    
    Returns:
    --------
    encoded : numpy array
        Encoded column
    mapping : dict
        Mapping used {value: code}
    """
    if mapping is None:
        unique_vals = np.unique(col)
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
    
    encoded = np.array([mapping.get(val, -1) for val in col])
    
    return encoded, mapping


def ordinal_encode(col, order):
    """
    Ordinal encode a categorical column with specified order
    
    Parameters:
    -----------
    col : numpy array
        Column to encode
    order : list
        Ordered list of values from low to high
        Example: ['<1', '1', '2', '3', ..., '>20']
    
    Returns:
    --------
    encoded : numpy array
        Encoded column (preserves order)
    mapping : dict
        Mapping used {value: code}
    """
    mapping = {val: idx for idx, val in enumerate(order)}
    encoded = np.array([mapping.get(val, -1) for val in col])
    
    return encoded, mapping


def one_hot_encode(col):
    """
    One-hot encode a categorical column
    
    Parameters:
    -----------
    col : numpy array
        Column to encode
    
    Returns:
    --------
    encoded_matrix : numpy array
        One-hot encoded matrix (n_samples x n_categories)
    categories : numpy array
        List of category names
    """
    unique_vals = np.unique(col)
    n_samples = len(col)
    n_categories = len(unique_vals)
    
    val_to_idx = {val: idx for idx, val in enumerate(unique_vals)}
    
    encoded_matrix = np.zeros((n_samples, n_categories), dtype=int)
    
    for i, val in enumerate(col):
        idx = val_to_idx[val]
        encoded_matrix[i, idx] = 1
    
    return encoded_matrix, unique_vals


# ============================================================================
# PART 5: FEATURE ENGINEERING
# ============================================================================

def create_binned_feature(arr, bins, labels=None):
    """
    Create binned categorical feature from numerical feature
    
    Parameters:
    -----------
    arr : numpy array
        Numerical array to bin
    bins : list
        Bin edges (e.g., [0, 0.7, 0.85, 1.0])
    labels : list (optional)
        Labels for bins (e.g., ['Low', 'Medium', 'High'])
        If None, uses bin indices (0, 1, 2, ...)
    
    Returns:
    --------
    binned : numpy array
        Binned feature
    """
    if labels is None:
        labels = list(range(len(bins) - 1))
    
    binned = np.zeros(len(arr), dtype=object)
    
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:  # Last bin
            mask = arr >= bins[i]
        else:
            mask = (arr >= bins[i]) & (arr < bins[i + 1])
        binned[mask] = labels[i]
    
    return binned


def create_interaction_feature(col1, col2):
    """
    Create interaction feature (element-wise multiplication)
    
    Parameters:
    -----------
    col1 : numpy array
        First feature
    col2 : numpy array
        Second feature
    
    Returns:
    --------
    interaction : numpy array
        Interaction feature (col1 * col2)
    """
    return col1 * col2


def create_ratio_feature(numerator, denominator, add_constant=1):
    """
    Create ratio feature with constant to avoid division by zero
    
    Parameters:
    -----------
    numerator : numpy array
        Numerator values
    denominator : numpy array
        Denominator values
    add_constant : float
        Constant added to denominator (default: 1)
    
    Returns:
    --------
    ratio : numpy array
        Ratio feature
    """
    return numerator / (denominator + add_constant)


def create_polynomial_features(arr, degree=2):
    """
    Create polynomial features up to specified degree
    
    Parameters:
    -----------
    arr : numpy array
        Input feature
    degree : int
        Maximum polynomial degree (default: 2)
    
    Returns:
    --------
    poly_features : numpy array
        Matrix with polynomial features (n_samples, degree)
        Columns: [x, x^2, x^3, ..., x^degree]
    """
    n_samples = len(arr)
    poly_features = np.zeros((n_samples, degree))
    
    for d in range(1, degree + 1):
        poly_features[:, d - 1] = arr ** d
    
    return poly_features


def create_log_transform(arr, add_constant=1):
    """
    Create log-transformed feature
    
    Parameters:
    -----------
    arr : numpy array
        Input feature (must be positive)
    add_constant : float
        Constant added before log (default: 1)
        Used to handle zero values
    
    Returns:
    --------
    log_feature : numpy array
        Log-transformed feature
    """
    return np.log(arr + add_constant)


def create_binary_threshold_feature(arr, threshold):
    """
    Create binary feature based on threshold
    
    Parameters:
    -----------
    arr : numpy array
        Input feature
    threshold : float
        Threshold value
    
    Returns:
    --------
    binary : numpy array
        Binary feature (1 if >= threshold, 0 otherwise)
    """
    return (arr >= threshold).astype(int)


# ============================================================================
# PART 6: SCALING
# ============================================================================

def min_max_normalize(X, feature_min=None, feature_max=None):
    """
    Min-Max Normalization: Scale features to [0, 1]
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix (n_samples, n_features)
    feature_min : numpy array (optional)
        Min values for each feature
    feature_max : numpy array (optional)
        Max values for each feature
    
    Returns:
    --------
    X_normalized : numpy array
        Normalized feature matrix
    feature_min : numpy array
        Min values used
    feature_max : numpy array
        Max values used
    """
    if feature_min is None:
        feature_min = np.min(X, axis=0)
    if feature_max is None:
        feature_max = np.max(X, axis=0)
    
    range_vals = feature_max - feature_min
    range_vals[range_vals == 0] = 1
    
    X_normalized = (X - feature_min) / range_vals
    
    return X_normalized, feature_min, feature_max


def z_score_standardize(X, feature_mean=None, feature_std=None):
    """
    Z-score Standardization: Scale to mean=0, std=1
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix (n_samples, n_features)
    feature_mean : numpy array (optional)
        Mean values for each feature
    feature_std : numpy array (optional)
        Std values for each feature
    
    Returns:
    --------
    X_standardized : numpy array
        Standardized feature matrix
    feature_mean : numpy array
        Mean values used
    feature_std : numpy array
        Std values used
    """
    if feature_mean is None:
        feature_mean = np.mean(X, axis=0)
    if feature_std is None:
        feature_std = np.std(X, axis=0)
    
    feature_std[feature_std == 0] = 1
    
    X_standardized = (X - feature_mean) / feature_std
    
    return X_standardized, feature_mean, feature_std


def robust_scale(X, feature_median=None, feature_iqr=None):
    """
    Robust Scaling: Scale using median and IQR (robust to outliers)
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix (n_samples, n_features)
    feature_median : numpy array (optional)
        Median values for each feature
    feature_iqr : numpy array (optional)
        IQR values for each feature
    
    Returns:
    --------
    X_scaled : numpy array
        Scaled feature matrix
    feature_median : numpy array
        Median values used
    feature_iqr : numpy array
        IQR values used
    """
    if feature_median is None:
        feature_median = np.median(X, axis=0)
    if feature_iqr is None:
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)
        feature_iqr = Q3 - Q1
    
    feature_iqr[feature_iqr == 0] = 1
    
    X_scaled = (X - feature_median) / feature_iqr
    
    return X_scaled, feature_median, feature_iqr


# ============================================================================
# PART 7: STATISTICAL FUNCTIONS
# ============================================================================

def calculate_correlation_matrix(data):
    """
    Calculate Pearson correlation matrix using NumPy
    
    Parameters:
    -----------
    data : numpy array
        Data matrix (n_samples, n_features)
    
    Returns:
    --------
    corr_matrix : numpy array
        Correlation matrix (n_features, n_features)
    """
    # Center the data (subtract mean)
    data_centered = data - np.mean(data, axis=0)
    
    # Calculate covariance matrix
    cov_matrix = np.dot(data_centered.T, data_centered) / (data.shape[0] - 1)
    
    # Calculate standard deviations
    std_devs = np.sqrt(np.diag(cov_matrix))
    
    # Avoid division by zero
    std_devs[std_devs == 0] = 1
    
    # Calculate correlation matrix
    corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
    
    return corr_matrix


def calculate_covariance_matrix(data):
    """
    Calculate covariance matrix using NumPy
    
    Parameters:
    -----------
    data : numpy array
        Data matrix (n_samples, n_features)
    
    Returns:
    --------
    cov_matrix : numpy array
        Covariance matrix (n_features, n_features)
    """
    data_centered = data - np.mean(data, axis=0)
    cov_matrix = np.dot(data_centered.T, data_centered) / (data.shape[0] - 1)
    
    return cov_matrix


def t_test_two_samples(sample1, sample2):
    """
    Independent two-sample t-test
    
    H0: mean(sample1) = mean(sample2)
    H1: mean(sample1) ≠ mean(sample2)
    
    Parameters:
    -----------
    sample1 : numpy array
        First sample
    sample2 : numpy array
        Second sample
    
    Returns:
    --------
    t_statistic : float
        T-test statistic
    df : int
        Degrees of freedom
    """
    n1, n2 = len(sample1), len(sample2)
    mean1, mean2 = np.mean(sample1), np.mean(sample2)
    var1, var2 = np.var(sample1, ddof=1), np.var(sample2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # T-statistic
    t_stat = (mean1 - mean2) / (pooled_std * np.sqrt(1/n1 + 1/n2))
    
    # Degrees of freedom
    df = n1 + n2 - 2
    
    return t_stat, df


def chi_square_test(observed, expected=None):
    """
    Chi-square goodness of fit test
    
    H0: Observed distribution = Expected distribution
    H1: Distributions are different
    
    Parameters:
    -----------
    observed : numpy array
        Observed frequencies
    expected : numpy array (optional)
        Expected frequencies
        If None, assumes uniform distribution
    
    Returns:
    --------
    chi2_statistic : float
        Chi-square test statistic
    df : int
        Degrees of freedom
    """
    if expected is None:
        total = np.sum(observed)
        expected = np.full_like(observed, total / len(observed), dtype=float)
    
    chi2 = np.sum((observed - expected) ** 2 / expected)
    df = len(observed) - 1
    
    return chi2, df


# ============================================================================
# PART 8: TRAIN-TEST SPLIT
# ============================================================================

def train_test_split_numpy(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix
    y : numpy array
        Target vector
    test_size : float
        Proportion of test set (default: 0.2)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
    """
    np.random.seed(random_state)
    
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test


def k_fold_split(X, y, n_folds=5, random_state=42):
    """
    K-Fold cross-validation split
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix
    y : numpy array
        Target vector
    n_folds : int
        Number of folds (default: 5)
    random_state : int
        Random seed
    
    Returns:
    --------
    folds : list of tuples
        List of (train_indices, val_indices) for each fold
    """
    np.random.seed(random_state)
    
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    fold_size = n_samples // n_folds
    folds = []
    
    for i in range(n_folds):
        val_start = i * fold_size
        val_end = (i + 1) * fold_size if i < n_folds - 1 else n_samples
        
        val_indices = indices[val_start:val_end]
        train_indices = np.concatenate([indices[:val_start], indices[val_end:]])
        
        folds.append((train_indices, val_indices))
    
    return folds