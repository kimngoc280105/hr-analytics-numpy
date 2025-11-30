"""
Models Module
Machine Learning models implemented from scratch using NumPy
"""

import numpy as np


# ============================================================================
# PART 1: ACTIVATION FUNCTIONS & UTILITIES
# ============================================================================

def sigmoid(z):
    """
    Sigmoid activation function with numerical stability
    
    Parameters:
    -----------
    z : numpy array
        Linear combination
    
    Returns:
    --------
    a : numpy array
        Sigmoid activation
    """
    return np.where(z >= 0,
                   1 / (1 + np.exp(-z)),
                   np.exp(z) / (1 + np.exp(z)))


def sigmoid_derivative(a):
    """
    Derivative of sigmoid function
    
    Parameters:
    -----------
    a : numpy array
        Sigmoid output
    
    Returns:
    --------
    derivative : numpy array
    """
    return a * (1 - a)


# ============================================================================
# PART 2: LOSS FUNCTIONS
# ============================================================================

def compute_binary_crossentropy_loss(y_true, y_pred):
    """
    Compute binary cross-entropy loss with numerical stability
    
    Parameters:
    -----------
    y_true : numpy array
        True labels (0 or 1)
    y_pred : numpy array
        Predicted probabilities
    
    Returns:
    --------
    loss : float
        Binary cross-entropy loss
    """
    m = len(y_true)
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss


def compute_mse_loss(y_true, y_pred):
    """
    Compute Mean Squared Error loss
    
    Parameters:
    -----------
    y_true : numpy array
        True values
    y_pred : numpy array
        Predicted values
    
    Returns:
    --------
    loss : float
        MSE loss
    """
    return np.mean((y_pred - y_true) ** 2)


def compute_mae_loss(y_true, y_pred):
    """
    Compute Mean Absolute Error loss
    
    Parameters:
    -----------
    y_true : numpy array
        True values
    y_pred : numpy array
        Predicted values
    
    Returns:
    --------
    loss : float
        MAE loss
    """
    return np.mean(np.abs(y_pred - y_true))


# ============================================================================
# PART 3: EVALUATION METRICS
# ============================================================================

def compute_accuracy(y_true, y_pred):
    """
    Compute accuracy
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels (not probabilities)
    
    Returns:
    --------
    accuracy : float
        Accuracy score
    """
    return np.mean(y_pred == y_true)


def confusion_matrix_numpy(y_true, y_pred):
    """
    Compute confusion matrix for binary classification
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels
    
    Returns:
    --------
    cm : numpy array, shape (2, 2)
        Confusion matrix:
        [[TN, FP],
         [FN, TP]]
    """
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    cm = np.array([[TN, FP],
                   [FN, TP]])
    return cm


def calculate_metrics(y_true, y_pred):
    """
    Calculate all classification metrics
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels
    
    Returns:
    --------
    metrics : dict
        Dictionary containing all metrics:
        - confusion_matrix
        - accuracy
        - precision
        - recall
        - f1_score
        - specificity
        - TP, TN, FP, FN
    """
    cm = confusion_matrix_numpy(y_true, y_pred)
    TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    
    metrics = {
        'confusion_matrix': cm,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'specificity': specificity,
        'TP': int(TP),
        'TN': int(TN),
        'FP': int(FP),
        'FN': int(FN)
    }
    
    return metrics


def calculate_roc_auc(y_true, y_pred_proba):
    """
    Calculate ROC curve and AUC score using NumPy
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred_proba : numpy array
        Predicted probabilities
    
    Returns:
    --------
    fpr : numpy array
        False positive rates
    tpr : numpy array
        True positive rates
    auc : float
        Area under ROC curve
    """
    # Sort by predicted probability (descending)
    sorted_indices = np.argsort(y_pred_proba)[::-1]
    y_true_sorted = y_true[sorted_indices]
    
    # Calculate TPR and FPR at different thresholds
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    if n_pos == 0 or n_neg == 0:
        return np.array([0, 1]), np.array([0, 1]), 0.5
    
    tpr_list = [0]
    fpr_list = [0]
    
    tp = 0
    fp = 0
    
    for i in range(len(y_true_sorted)):
        if y_true_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)
    
    tpr = np.array(tpr_list)
    fpr = np.array(fpr_list)
    
    # Calculate AUC using trapezoidal rule
    auc = np.trapz(tpr, fpr)
    
    return fpr, tpr, auc


def print_classification_report(metrics, model_name="Model"):
    """
    Print formatted classification report
    
    Parameters:
    -----------
    metrics : dict
        Metrics dictionary from calculate_metrics()
    model_name : str
        Name of the model
    """
    print(f"\n{'='*60}")
    print(f"{model_name} - CLASSIFICATION REPORT")
    print(f"{'='*60}")
    
    print(f"\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    print(f"                 Predicted")
    print(f"               0         1")
    print(f"Actual  0   {cm[0,0]:4d}     {cm[0,1]:4d}   (TN, FP)")
    print(f"        1   {cm[1,0]:4d}     {cm[1,1]:4d}   (FN, TP)")
    
    print(f"\nMetrics:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}")
    print(f"  F1-Score:    {metrics['f1_score']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    
    print(f"\nDetailed Counts:")
    print(f"  True Positives:  {metrics['TP']}")
    print(f"  True Negatives:  {metrics['TN']}")
    print(f"  False Positives: {metrics['FP']}")
    print(f"  False Negatives: {metrics['FN']}")
    
    print(f"{'='*60}\n")


# ============================================================================
# PART 4: LOGISTIC REGRESSION
# ============================================================================

class LogisticRegressionNumPy:
    """
    Logistic Regression implemented from scratch using NumPy
    with gradient descent optimization
    """
    
    def __init__(self, learning_rate=0.01, num_iterations=1000, 
                 regularization=None, lambda_reg=0.01, verbose=True):
        """
        Initialize Logistic Regression
        
        Parameters:
        -----------
        learning_rate : float
            Learning rate for gradient descent
        num_iterations : int
            Number of training iterations
        regularization : str or None
            Type of regularization: 'l1', 'l2', or None
        lambda_reg : float
            Regularization strength
        verbose : bool
            Print training progress
        """
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.regularization = regularization
        self.lambda_reg = lambda_reg
        self.verbose = verbose
        
        self.weights = None
        self.bias = None
        
        self.loss_history = []
        self.accuracy_history = []
    
    
    def fit(self, X, y):
        """
        Train the model using gradient descent
        
        Parameters:
        -----------
        X : numpy array, shape (m, n)
            Training features
        y : numpy array, shape (m,)
            Training labels (0 or 1)
        """
        m, n = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.num_iterations):
            # Forward pass
            z = np.dot(X, self.weights) + self.bias
            y_pred = sigmoid(z)
            
            # Compute loss
            loss = compute_binary_crossentropy_loss(y, y_pred)
            
            # Add regularization to loss
            if self.regularization == 'l2':
                loss += (self.lambda_reg / (2 * m)) * np.sum(self.weights ** 2)
            elif self.regularization == 'l1':
                loss += (self.lambda_reg / m) * np.sum(np.abs(self.weights))
            
            # Compute accuracy
            y_pred_class = (y_pred >= 0.5).astype(int)
            accuracy = compute_accuracy(y, y_pred_class)
            
            self.loss_history.append(loss)
            self.accuracy_history.append(accuracy)
            
            # Backward pass
            dz = y_pred - y
            dw = (1/m) * np.dot(X.T, dz)
            db = (1/m) * np.sum(dz)
            
            # Add regularization to gradients
            if self.regularization == 'l2':
                dw += (self.lambda_reg / m) * self.weights
            elif self.regularization == 'l1':
                dw += (self.lambda_reg / m) * np.sign(self.weights)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Print progress
            if self.verbose and (i % 100 == 0 or i == self.num_iterations - 1):
                print(f"Iteration {i:4d}: Loss = {loss:.4f}, Accuracy = {accuracy:.4f}")
        
        if self.verbose:
            print(f"\nTraining completed!")
            print(f"Final Loss: {self.loss_history[-1]:.4f}")
            print(f"Final Training Accuracy: {self.accuracy_history[-1]:.4f}")
    
    
    def predict_proba(self, X):
        """
        Predict probabilities
        
        Parameters:
        -----------
        X : numpy array, shape (m, n)
            Input features
        
        Returns:
        --------
        probabilities : numpy array, shape (m,)
            Predicted probabilities for class 1
        """
        z = np.dot(X, self.weights) + self.bias
        probabilities = sigmoid(z)
        return probabilities
    
    
    def predict(self, X, threshold=0.5):
        """
        Predict class labels
        
        Parameters:
        -----------
        X : numpy array, shape (m, n)
            Input features
        threshold : float
            Decision threshold (default: 0.5)
        
        Returns:
        --------
        predictions : numpy array, shape (m,)
            Predicted class labels (0 or 1)
        """
        probabilities = self.predict_proba(X)
        predictions = (probabilities >= threshold).astype(int)
        return predictions
    
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance based on absolute weight values
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
        
        Returns:
        --------
        importance_sorted : list of tuples
            Sorted list of (feature_name, weight, abs_weight)
        """
        importance = [(name, self.weights[i], abs(self.weights[i])) 
                     for i, name in enumerate(feature_names)]
        importance_sorted = sorted(importance, key=lambda x: x[2], reverse=True)
        return importance_sorted
    
    
    def print_feature_importance(self, feature_names, top_n=10):
        """
        Print top N most important features
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
        top_n : int
            Number of top features to display
        """
        importance_sorted = self.get_feature_importance(feature_names)
        
        print(f"\n{'='*70}")
        print(f"TOP {top_n} MOST IMPORTANT FEATURES")
        print(f"{'='*70}")
        print(f"{'Rank':<6} {'Feature':<40} {'Weight':<12} {'Abs Weight':<12}")
        print("-"*70)
        
        for rank, (name, weight, abs_weight) in enumerate(importance_sorted[:top_n], 1):
            feature_display = name if len(name) <= 37 else name[:37] + '...'
            print(f"{rank:<6} {feature_display:<40} {weight:<12.4f} {abs_weight:<12.4f}")
        
        print(f"{'='*70}\n")


# ============================================================================
# PART 5: CROSS-VALIDATION
# ============================================================================

def cross_validate_model(model_class, X, y, k_folds=5, **model_params):
    """
    Perform K-fold cross-validation
    
    Parameters:
    -----------
    model_class : class
        Model class (e.g., LogisticRegressionNumPy)
    X : numpy array, shape (m, n)
        Feature matrix
    y : numpy array, shape (m,)
        Target vector
    k_folds : int
        Number of folds (default: 5)
    **model_params : dict
        Parameters to pass to model constructor
    
    Returns:
    --------
    cv_results : dict
        Cross-validation results with mean and std for each metric
    fold_models : list
        List of trained models from each fold
    """
    # Import k_fold_split from data_processing
    from data_processing import k_fold_split
    
    folds = k_fold_split(X, y, n_folds=k_folds)
    
    fold_results = []
    fold_models = []
    
    print(f"\n{'='*70}")
    print(f"PERFORMING {k_folds}-FOLD CROSS-VALIDATION")
    print(f"{'='*70}\n")
    
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"Fold {fold_idx + 1}/{k_folds}")
        print("-"*70)
        
        # Split data
        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        
        # Train model
        model = model_class(**model_params)
        model.verbose = False  # Don't print training progress for each fold
        model.fit(X_train_fold, y_train_fold)
        
        # Predict
        y_pred = model.predict(X_val_fold)
        y_pred_proba = model.predict_proba(X_val_fold)
        
        # Calculate metrics
        metrics = calculate_metrics(y_val_fold, y_pred)
        
        # Calculate AUC
        _, _, auc = calculate_roc_auc(y_val_fold, y_pred_proba)
        metrics['auc'] = auc
        
        fold_results.append(metrics)
        fold_models.append(model)
        
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")
        print()
    
    # Aggregate results
    cv_results = {
        'accuracy': {
            'mean': np.mean([r['accuracy'] for r in fold_results]),
            'std': np.std([r['accuracy'] for r in fold_results]),
            'folds': [r['accuracy'] for r in fold_results]
        },
        'precision': {
            'mean': np.mean([r['precision'] for r in fold_results]),
            'std': np.std([r['precision'] for r in fold_results]),
            'folds': [r['precision'] for r in fold_results]
        },
        'recall': {
            'mean': np.mean([r['recall'] for r in fold_results]),
            'std': np.std([r['recall'] for r in fold_results]),
            'folds': [r['recall'] for r in fold_results]
        },
        'f1_score': {
            'mean': np.mean([r['f1_score'] for r in fold_results]),
            'std': np.std([r['f1_score'] for r in fold_results]),
            'folds': [r['f1_score'] for r in fold_results]
        },
        'auc': {
            'mean': np.mean([r['auc'] for r in fold_results]),
            'std': np.std([r['auc'] for r in fold_results]),
            'folds': [r['auc'] for r in fold_results]
        }
    }
    
    # Print summary
    print("="*70)
    print("CROSS-VALIDATION SUMMARY")
    print("="*70)
    print(f"{'Metric':<15} {'Mean':<15} {'Std Dev':<15}")
    print("-"*70)
    print(f"{'Accuracy':<15} {cv_results['accuracy']['mean']:<15.4f} {cv_results['accuracy']['std']:<15.4f}")
    print(f"{'Precision':<15} {cv_results['precision']['mean']:<15.4f} {cv_results['precision']['std']:<15.4f}")
    print(f"{'Recall':<15} {cv_results['recall']['mean']:<15.4f} {cv_results['recall']['std']:<15.4f}")
    print(f"{'F1-Score':<15} {cv_results['f1_score']['mean']:<15.4f} {cv_results['f1_score']['std']:<15.4f}")
    print(f"{'AUC':<15} {cv_results['auc']['mean']:<15.4f} {cv_results['auc']['std']:<15.4f}")
    print("="*70 + "\n")
    
    return cv_results, fold_models


# ============================================================================
# PART 6: HYPERPARAMETER TUNING
# ============================================================================

def grid_search_cv(model_class, X, y, param_grid, k_folds=5, metric='f1_score'):
    """
    Perform grid search with cross-validation
    
    Parameters:
    -----------
    model_class : class
        Model class
    X : numpy array
        Feature matrix
    y : numpy array
        Target vector
    param_grid : dict
        Dictionary of parameters to search
        Example: {'learning_rate': [0.001, 0.01, 0.1],
                  'num_iterations': [500, 1000, 2000]}
    k_folds : int
        Number of folds for cross-validation
    metric : str
        Metric to optimize ('accuracy', 'f1_score', 'auc')
    
    Returns:
    --------
    best_params : dict
        Best parameters found
    best_score : float
        Best score achieved
    results : list
        List of all results
    """
    from itertools import product
    
    # Generate all combinations of parameters
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combinations = list(product(*param_values))
    
    print(f"\n{'='*70}")
    print(f"GRID SEARCH - Testing {len(param_combinations)} combinations")
    print(f"Optimizing for: {metric}")
    print(f"{'='*70}\n")
    
    results = []
    best_score = -np.inf
    best_params = None
    
    for idx, param_combo in enumerate(param_combinations, 1):
        # Create parameter dictionary
        params = dict(zip(param_names, param_combo))
        
        print(f"Combination {idx}/{len(param_combinations)}: {params}")
        
        # Perform cross-validation
        cv_results, _ = cross_validate_model(model_class, X, y, k_folds=k_folds, 
                                            verbose=False, **params)
        
        score = cv_results[metric]['mean']
        
        results.append({
            'params': params,
            'score': score,
            'cv_results': cv_results
        })
        
        if score > best_score:
            best_score = score
            best_params = params
        
        print(f"  {metric}: {score:.4f}\n")
    
    print("="*70)
    print("GRID SEARCH RESULTS")
    print("="*70)
    print(f"Best {metric}: {best_score:.4f}")
    print(f"Best parameters: {best_params}")
    print("="*70 + "\n")
    
    return best_params, best_score, results