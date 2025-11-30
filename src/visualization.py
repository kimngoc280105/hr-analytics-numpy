"""
Visualization Module - Professional Edition
Modular, reusable plotting functions for data analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# LAYER 1: ATOMIC PLOT FUNCTIONS (Reusable Building Blocks)
# ============================================================================

def plot_histogram_comparison(values_group1, values_group2, 
                              labels=None, 
                              feature_name='Feature',
                              bins=50,
                              colors=None,
                              figsize=(10, 6),
                              show_means=True,
                              alpha=0.6):
    """
    Plot overlapping histograms for two groups
    
    Parameters:
    -----------
    values_group1 : numpy array
        Values for first group
    values_group2 : numpy array
        Values for second group
    labels : list of str
        Labels for groups (default: ['Group 1', 'Group 2'])
    feature_name : str
        Name of feature for axis label
    bins : int
        Number of histogram bins
    colors : list of str
        Colors for each group (default: ['#27ae60', '#e74c3c'])
    figsize : tuple
        Figure size
    show_means : bool
        Whether to show mean lines
    alpha : float
        Transparency (0-1)
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if labels is None:
        labels = ['Group 1', 'Group 2']
    if colors is None:
        colors = ['#27ae60', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot histograms
    ax.hist(values_group1, bins=bins, alpha=alpha, label=labels[0],
            color=colors[0], edgecolor='black', linewidth=0.5)
    ax.hist(values_group2, bins=bins, alpha=alpha, label=labels[1],
            color=colors[1], edgecolor='black', linewidth=0.5)
    
    # Show mean lines if requested
    if show_means:
        mean1 = np.mean(values_group1)
        mean2 = np.mean(values_group2)
        ax.axvline(mean1, color=colors[0], linestyle='--', linewidth=2, alpha=0.8)
        ax.axvline(mean2, color=colors[1], linestyle='--', linewidth=2, alpha=0.8)
    
    ax.set_xlabel(feature_name, fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title(f'Distribution of {feature_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_boxplot_comparison(values_group1, values_group2,
                            labels=None,
                            feature_name='Feature',
                            figsize=(8, 6),
                            colors=None,
                            show_means=True):
    """
    Plot side-by-side boxplots for two groups
    
    Parameters:
    -----------
    values_group1 : numpy array
        Values for first group
    values_group2 : numpy array
        Values for second group
    labels : list of str
        Labels for groups
    feature_name : str
        Name of feature
    figsize : tuple
        Figure size
    colors : list of str
        Colors for boxplots
    show_means : bool
        Whether to show mean markers
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if labels is None:
        labels = ['Group 1', 'Group 2']
    if colors is None:
        colors = ['#27ae60', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bp = ax.boxplot([values_group1, values_group2],
                     labels=labels,
                     patch_artist=True,
                     widths=0.6,
                     showmeans=show_means,
                     meanprops=dict(marker='D', markerfacecolor='yellow',
                                  markersize=8, markeredgecolor='black'))
    
    # Color boxes
    for i, (patch, color) in enumerate(zip(bp['boxes'], colors)):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Style whiskers and caps
    for whisker in bp['whiskers']:
        whisker.set(linewidth=1.5)
    for cap in bp['caps']:
        cap.set(linewidth=1.5)
    
    ax.set_ylabel(feature_name, fontsize=12, fontweight='bold')
    ax.set_title(f'{feature_name} - Boxplot Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_violin_comparison(values_group1, values_group2,
                           labels=None,
                           feature_name='Feature',
                           figsize=(8, 6),
                           colors=None):
    """
    Plot side-by-side violin plots for two groups
    
    Parameters:
    -----------
    values_group1 : numpy array
        Values for first group
    values_group2 : numpy array
        Values for second group
    labels : list of str
        Labels for groups
    feature_name : str
        Name of feature
    figsize : tuple
        Figure size
    colors : list of str
        Colors for violins
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if labels is None:
        labels = ['Group 1', 'Group 2']
    if colors is None:
        colors = ['#27ae60', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    parts = ax.violinplot([values_group1, values_group2],
                          positions=[0, 1],
                          showmeans=True,
                          showmedians=True,
                          widths=0.7)
    
    # Color violin bodies
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.5)
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(feature_name, fontsize=12, fontweight='bold')
    ax.set_title(f'{feature_name} - Violin Plot', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_scatter_with_jitter(values_group1, values_group2,
                             labels=None,
                             feature_name='Feature',
                             target_name='Target',
                             figsize=(10, 6),
                             colors=None,
                             alpha=0.15,
                             s=20,
                             jitter_strength=0.03):
    """
    Plot scatter plot with jitter for categorical target
    
    Parameters:
    -----------
    values_group1 : numpy array
        Values for first group
    values_group2 : numpy array
        Values for second group
    labels : list of str
        Labels for groups
    feature_name : str
        Name of feature (x-axis)
    target_name : str
        Name of target (y-axis)
    figsize : tuple
        Figure size
    colors : list of str
        Colors for groups
    alpha : float
        Point transparency
    s : int
        Point size
    jitter_strength : float
        Strength of jitter
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if labels is None:
        labels = ['Group 1', 'Group 2']
    if colors is None:
        colors = ['#27ae60', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add jitter
    np.random.seed(42)
    jitter_1 = np.random.normal(0, jitter_strength, len(values_group1))
    jitter_2 = np.random.normal(1, jitter_strength, len(values_group2))
    
    ax.scatter(values_group1, jitter_1, alpha=alpha, s=s,
              color=colors[0], label=labels[0], edgecolors='none')
    ax.scatter(values_group2, jitter_2, alpha=alpha, s=s,
              color=colors[1], label=labels[1], edgecolors='none')
    
    ax.set_xlabel(feature_name, fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{target_name} (with jitter)', fontsize=12, fontweight='bold')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels)
    ax.set_title(f'{feature_name} vs {target_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_bar_chart(categories, values,
                   xlabel='Category',
                   ylabel='Value',
                   title='Bar Chart',
                   figsize=(10, 6),
                   color='#3498db',
                   show_values=True,
                   rotation=45):
    """
    Plot bar chart
    
    Parameters:
    -----------
    categories : list or numpy array
        Category labels
    values : numpy array
        Values for each category
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    title : str
        Plot title
    figsize : tuple
        Figure size
    color : str
        Bar color
    show_values : bool
        Whether to show value labels on bars
    rotation : int
        X-tick label rotation
    
    Returns:
    --------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(categories))
    bars = ax.bar(x_pos, values, color=color, alpha=0.8,
                  edgecolor='black', linewidth=1.5)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories, rotation=rotation, ha='right', fontsize=10)
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels if requested
    if show_values:
        for i, v in enumerate(values):
            label = f'{v:,}' if isinstance(v, int) else f'{v:.1f}'
            ax.text(i, v + max(values)*0.01, label,
                   ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_stacked_bar_chart(categories, values_group1, values_group2,
                           labels=None,
                           xlabel='Category',
                           ylabel='Count',
                           title='Stacked Bar Chart',
                           figsize=(10, 6),
                           colors=None,
                           rotation=45):
    """
    Plot stacked bar chart for two groups
    
    Parameters:
    -----------
    categories : list
        Category labels
    values_group1 : numpy array
        Values for first group (bottom)
    values_group2 : numpy array
        Values for second group (top)
    labels : list of str
        Labels for groups
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    title : str
        Plot title
    figsize : tuple
        Figure size
    colors : list of str
        Colors for groups
    rotation : int
        X-tick rotation
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if labels is None:
        labels = ['Group 1', 'Group 2']
    if colors is None:
        colors = ['#27ae60', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(categories))
    
    ax.bar(x_pos, values_group1, label=labels[0], color=colors[0],
          alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.bar(x_pos, values_group2, bottom=values_group1, label=labels[1],
          color=colors[1], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories, rotation=rotation, ha='right', fontsize=10)
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_line_chart(x_values, y_values,
                   xlabel='X',
                   ylabel='Y',
                   title='Line Chart',
                   figsize=(10, 6),
                   color='#e74c3c',
                   marker='o',
                   linewidth=2.5,
                   markersize=8,
                   show_values=True,
                   hline=None):
    """
    Plot line chart
    
    Parameters:
    -----------
    x_values : list or numpy array
        X-axis values (can be numeric or categorical)
    y_values : numpy array
        Y-axis values
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    title : str
        Plot title
    figsize : tuple
        Figure size
    color : str
        Line color
    marker : str
        Marker style
    linewidth : float
        Line width
    markersize : int
        Marker size
    show_values : bool
        Whether to show value labels
    hline : float or None
        Horizontal reference line value
    
    Returns:
    --------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(x_values))
    
    ax.plot(x_pos, y_values, marker=marker, linewidth=linewidth,
           markersize=markersize, color=color, label='Data')
    ax.fill_between(x_pos, y_values, alpha=0.3, color=color)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_values, rotation=45, ha='right', fontsize=10)
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # Add horizontal reference line if specified
    if hline is not None:
        ax.axhline(y=hline, color='orange', linestyle='--', linewidth=2,
                  label=f'Reference: {hline:.1f}')
        ax.legend(fontsize=10)
    
    # Show values on points if requested
    if show_values:
        for i, v in enumerate(y_values):
            ax.text(i, v + (max(y_values) - min(y_values))*0.02,
                   f'{v:.1f}', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(corr_matrix, feature_names,
                             figsize=(10, 8),
                             cmap='coolwarm',
                             annot=True,
                             fmt='.2f'):
    """
    Plot correlation matrix as heatmap
    
    Parameters:
    -----------
    corr_matrix : numpy array
        Correlation matrix (n_features x n_features)
    feature_names : list of str
        Names of features
    figsize : tuple
        Figure size
    cmap : str
        Colormap (default: 'coolwarm')
    annot : bool
        Show correlation values in cells
    fmt : str
        Format for annotations
    
    Returns:
    --------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(corr_matrix, cmap=cmap, aspect='auto', 
                   vmin=-1, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation', fontsize=11, fontweight='bold')
    
    # Set ticks
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(feature_names, fontsize=10)
    
    # Add annotations if requested
    if annot:
        for i in range(len(feature_names)):
            for j in range(len(feature_names)):
                text = ax.text(j, i, format(corr_matrix[i, j], fmt),
                             ha="center", va="center", 
                             color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
                             fontsize=9)
    
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def plot_pie_chart(values, labels,
                  title='Pie Chart',
                  figsize=(8, 8),
                  colors=None,
                  explode=None,
                  autopct='%1.1f%%',
                  startangle=90):
    """
    Plot pie chart for proportions
    
    Parameters:
    -----------
    values : numpy array or list
        Values for each slice
    labels : list of str
        Labels for each slice
    title : str
        Chart title
    figsize : tuple
        Figure size
    colors : list of str
        Colors for slices (default: pastel colors)
    explode : list of float
        Explode distance for each slice (default: None)
    autopct : str
        Format string for percentage display
    startangle : int
        Starting angle for first slice
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if colors is None:
        colors = plt.cm.Pastel1(np.linspace(0, 1, len(values)))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    wedges, texts, autotexts = ax.pie(values, 
                                       labels=labels,
                                       colors=colors,
                                       explode=explode,
                                       autopct=autopct,
                                       startangle=startangle,
                                       textprops={'fontsize': 11})
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    
    # Make label text bold
    for text in texts:
        text.set_fontweight('bold')
        text.set_fontsize(12)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, 
                         class_names=None,
                         figsize=(8, 6),
                         cmap='Blues',
                         normalize=False):
    """
    Plot confusion matrix heatmap
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels
    class_names : list of str
        Names for classes (default: ['Class 0', 'Class 1'])
    figsize : tuple
        Figure size
    cmap : str
        Colormap
    normalize : bool
        If True, normalize confusion matrix by row (true label)
    
    Returns:
    --------
    fig : matplotlib figure
    cm : numpy array
        Confusion matrix
    """
    if class_names is None:
        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        class_names = [f'Class {int(label)}' for label in unique_labels]
    
    # Calculate confusion matrix
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    
    for true_label, pred_label in zip(y_true, y_pred):
        cm[int(true_label), int(pred_label)] += 1
    
    # Normalize if requested
    if normalize:
        cm = cm.astype('float')
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        cm = cm / row_sums
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    
    # Set ticks
    ax.set(xticks=np.arange(n_classes),
           yticks=np.arange(n_classes),
           xticklabels=class_names,
           yticklabels=class_names,
           xlabel='Predicted Label',
           ylabel='True Label')
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''), 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig, cm


def plot_roc_curve(y_true, y_pred_proba,
                  figsize=(8, 6),
                  title='ROC Curve'):
    """
    Plot ROC curve with AUC score
    
    Parameters:
    -----------
    y_true : numpy array
        True binary labels (0 or 1)
    y_pred_proba : numpy array
        Predicted probabilities for positive class
    figsize : tuple
        Figure size
    title : str
        Plot title
    
    Returns:
    --------
    fig : matplotlib figure
    auc : float
        Area Under Curve
    """
    # Calculate ROC curve points
    thresholds = np.sort(np.unique(y_pred_proba))[::-1]
    
    tpr_list = []  # True Positive Rate
    fpr_list = []  # False Positive Rate
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Calculate TP, FP, TN, FN
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        # Calculate TPR and FPR
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        tpr_list.append(tpr)
        fpr_list.append(fpr)
    
    # Add endpoints
    tpr_list = [0] + tpr_list + [1]
    fpr_list = [0] + fpr_list + [1]
    
    # Calculate AUC using trapezoidal rule
    auc = 0
    for i in range(len(fpr_list) - 1):
        auc += (fpr_list[i+1] - fpr_list[i]) * (tpr_list[i] + tpr_list[i+1]) / 2
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot ROC curve
    ax.plot(fpr_list, tpr_list, color='#e74c3c', linewidth=2.5, 
            label=f'ROC Curve (AUC = {auc:.3f})')
    
    # Plot diagonal (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier', alpha=0.5)
    
    # Fill area under curve
    ax.fill_between(fpr_list, tpr_list, alpha=0.2, color='#e74c3c')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig, auc


def plot_feature_importance(feature_names, weights, 
                           top_n=15,
                           figsize=(10, 8),
                           title='Feature Importance'):
    """
    Plot feature importance with positive/negative colors
    
    Parameters:
    -----------
    feature_names : list of str
        Names of features
    weights : numpy array or list
        Feature weights/importance scores
    top_n : int
        Number of top features to show
    figsize : tuple
        Figure size
    title : str
        Plot title
    
    Returns:
    --------
    fig : matplotlib figure
    """
    # Sort by absolute value
    indices = np.argsort(np.abs(weights))[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_weights = [weights[i] for i in indices]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color based on sign
    colors = ['#27ae60' if w > 0 else '#e74c3c' for w in top_weights]
    
    # Horizontal bar chart
    y_pos = range(len(top_names))
    bars = ax.barh(y_pos, top_weights, color=colors, alpha=0.8, edgecolor='black')
    
    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=10)
    ax.set_xlabel('Weight', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Zero line
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_cv_results(metrics_dict, 
                   figsize=(10, 6),
                   title='Cross-Validation Results',
                   color='#3498db'):
    """
    Plot cross-validation results with mean +/- std
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary with metrics as keys, each containing 'mean' and 'std'
        Example: {'accuracy': {'mean': 0.85, 'std': 0.02}, ...}
    figsize : tuple
        Figure size
    title : str
        Plot title
    color : str
        Bar color
    
    Returns:
    --------
    fig : matplotlib figure
    """
    metrics_names = list(metrics_dict.keys())
    means = [metrics_dict[m]['mean'] for m in metrics_names]
    stds = [metrics_dict[m]['std'] for m in metrics_names]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(metrics_names))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, 
                  color=color, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Labels
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics_names], fontsize=11)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.02, f'{m:.3f}\n(+/-{s:.3f})', 
                ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_model_comparison(metrics_list, model1_scores, model2_scores,
                         model1_name='Baseline',
                         model2_name='Final (Tuned)',
                         figsize=(10, 6),
                         colors=None,
                         title='Model Performance Comparison'):
    """
    Plot comparison between two models
    
    Parameters:
    -----------
    metrics_list : list of str
        List of metric names
    model1_scores : list of float
        Scores for model 1
    model2_scores : list of float
        Scores for model 2
    model1_name : str
        Name of model 1
    model2_name : str
        Name of model 2
    figsize : tuple
        Figure size
    colors : list of str
        Colors for bars [model1_color, model2_color]
    title : str
        Plot title
    
    Returns:
    --------
    fig : matplotlib figure
    """
    if colors is None:
        colors = ['#3498db', '#27ae60']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(metrics_list))
    width = 0.35
    
    bars1 = ax.bar(x_pos - width/2, model1_scores, width, 
                   label=model1_name, color=colors[0], alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x_pos + width/2, model2_scores, width,
                   label=model2_name, color=colors[1], alpha=0.8, edgecolor='black')
    
    # Labels
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_list, fontsize=11)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


# ============================================================================
# LAYER 2: STATISTICS CALCULATION FUNCTIONS
# ============================================================================

def calculate_numerical_stats(values_group1, values_group2):
    """
    Calculate comprehensive statistics for numerical feature across two groups
    
    Parameters:
    -----------
    values_group1 : numpy array
        Values for first group
    values_group2 : numpy array
        Values for second group
    
    Returns:
    --------
    stats : dict
        Dictionary containing all statistics
    """
    stats = {
        'group1': {
            'mean': np.mean(values_group1),
            'median': np.median(values_group1),
            'std': np.std(values_group1),
            'min': np.min(values_group1),
            'max': np.max(values_group1),
            'count': len(values_group1)
        },
        'group2': {
            'mean': np.mean(values_group2),
            'median': np.median(values_group2),
            'std': np.std(values_group2),
            'min': np.min(values_group2),
            'max': np.max(values_group2),
            'count': len(values_group2)
        },
        'difference': {
            'mean_diff': np.mean(values_group2) - np.mean(values_group1),
            'median_diff': np.median(values_group2) - np.median(values_group1)
        }
    }
    
    # Calculate correlation if we have paired data
    all_values = np.concatenate([values_group1, values_group2])
    all_targets = np.concatenate([np.zeros(len(values_group1)), 
                                  np.ones(len(values_group2))])
    stats['correlation'] = np.corrcoef(all_values, all_targets)[0, 1]
    
    return stats


def calculate_categorical_stats(categories, target, top_n=None):
    """
    Calculate statistics for categorical feature vs binary target
    
    Parameters:
    -----------
    categories : numpy array
        Categorical feature values
    target : numpy array
        Binary target (0/1)
    top_n : int or None
        Return only top N categories by count
    
    Returns:
    --------
    stats_list : list of dict
        Statistics for each category
    """
    unique_cats, cat_counts = np.unique(categories, return_counts=True)
    
    # Sort by count
    sorted_indices = np.argsort(cat_counts)[::-1]
    unique_cats = unique_cats[sorted_indices]
    cat_counts = cat_counts[sorted_indices]
    
    # Limit to top_n if specified
    if top_n and len(unique_cats) > top_n:
        unique_cats = unique_cats[:top_n]
        cat_counts = cat_counts[:top_n]
        # Filter data
        mask_top = np.isin(categories, unique_cats)
        categories = categories[mask_top]
        target = target[mask_top]
    
    stats_list = []
    
    for cat in unique_cats:
        mask = categories == cat
        count = np.sum(mask)
        target_cat = target[mask]
        
        group0_count = np.sum(target_cat == 0)
        group1_count = np.sum(target_cat == 1)
        group0_pct = group0_count / count * 100
        group1_pct = group1_count / count * 100
        
        stats_list.append({
            'category': cat,
            'count': count,
            'group0_count': group0_count,
            'group1_count': group1_count,
            'group0_pct': group0_pct,
            'group1_pct': group1_pct
        })
    
    return stats_list


def calculate_binned_stats(values, target, bins, bin_labels):
    """
    Calculate statistics for binned numerical feature
    
    Parameters:
    -----------
    values : numpy array
        Numerical values
    target : numpy array
        Binary target
    bins : list
        Bin edges
    bin_labels : list
        Labels for bins
    
    Returns:
    --------
    stats_list : list of dict
        Statistics for each bin
    """
    stats_list = []
    
    for i in range(len(bins) - 1):
        # Create mask for this bin
        if i == len(bins) - 2:  # Last bin
            mask = (values >= bins[i]) & (values <= bins[i+1])
        else:
            mask = (values >= bins[i]) & (values < bins[i+1])
        
        count = np.sum(mask)
        
        if count > 0:
            target_bin = target[mask]
            group0_pct = np.sum(target_bin == 0) / count * 100
            group1_pct = np.sum(target_bin == 1) / count * 100
            
            stats_list.append({
                'bin_label': bin_labels[i],
                'count': count,
                'group0_pct': group0_pct,
                'group1_pct': group1_pct
            })
        else:
            stats_list.append({
                'bin_label': bin_labels[i],
                'count': 0,
                'group0_pct': 0,
                'group1_pct': 0
            })
    
    return stats_list


def print_numerical_stats(stats, feature_name, group_names=None):
    """
    Print numerical statistics in formatted table
    
    Parameters:
    -----------
    stats : dict
        Statistics dictionary from calculate_numerical_stats()
    feature_name : str
        Name of feature
    group_names : list of str
        Names for groups (default: ['Group 1', 'Group 2'])
    """
    if group_names is None:
        group_names = ['Group 1', 'Group 2']
    
    print(f"\n{'='*80}")
    print(f"{feature_name.upper()} - NUMERICAL ANALYSIS")
    print(f"{'='*80}\n")
    
    print(f"{'Metric':<20} {group_names[0]:<20} {group_names[1]:<20} {'Difference':<15}")
    print("-" * 80)
    
    g1, g2 = stats['group1'], stats['group2']
    
    print(f"{'Mean':<20} {g1['mean']:<20.3f} {g2['mean']:<20.3f} {stats['difference']['mean_diff']:<15.3f}")
    print(f"{'Median':<20} {g1['median']:<20.3f} {g2['median']:<20.3f} {stats['difference']['median_diff']:<15.3f}")
    print(f"{'Std Dev':<20} {g1['std']:<20.3f} {g2['std']:<20.3f} {'-':<15}")
    print(f"{'Min':<20} {g1['min']:<20.3f} {g2['min']:<20.3f} {'-':<15}")
    print(f"{'Max':<20} {g1['max']:<20.3f} {g2['max']:<20.3f} {'-':<15}")
    print(f"{'Count':<20} {g1['count']:<20} {g2['count']:<20} {'-':<15}")
    
    print(f"\nCorrelation coefficient: {stats['correlation']:.4f}")
    
    corr = abs(stats['correlation'])
    if corr < 0.1:
        strength = "Very Weak"
    elif corr < 0.3:
        strength = "Weak"
    elif corr < 0.5:
        strength = "Moderate"
    else:
        strength = "Strong"
    
    direction = "Positive" if stats['correlation'] > 0 else "Negative"
    print(f"   → {strength} {direction} correlation\n")


def print_categorical_stats(stats_list, feature_name, group_names=None):
    """
    Print categorical statistics in formatted table
    
    Parameters:
    -----------
    stats_list : list of dict
        Statistics list from calculate_categorical_stats()
    feature_name : str
        Name of feature
    group_names : list of str
        Names for groups
    """
    if group_names is None:
        group_names = ['Group 0', 'Group 1']
    
    print(f"\n{'='*80}")
    print(f"{feature_name.upper()} - CATEGORICAL ANALYSIS")
    print(f"{'='*80}\n")
    
    print(f"{'Category':<30} {'Count':<12} {group_names[0]+' %':<12} {group_names[1]+' %':<12}")
    print("-" * 80)
    
    total_count = sum([s['count'] for s in stats_list])
    total_group0 = sum([s['group0_count'] for s in stats_list])
    total_group1 = sum([s['group1_count'] for s in stats_list])
    
    for s in stats_list:
        cat_display = s['category'] if len(s['category']) <= 27 else s['category'][:27] + '...'
        print(f"{cat_display:<30} {s['count']:<12} {s['group0_pct']:<12.2f} {s['group1_pct']:<12.2f}")
    
    print("-" * 80)
    overall_group0_pct = total_group0 / total_count * 100
    overall_group1_pct = total_group1 / total_count * 100
    print(f"{'OVERALL':<30} {total_count:<12} {overall_group0_pct:<12.2f} {overall_group1_pct:<12.2f}")
    print(f"\nOverall {group_names[1]} rate: {overall_group1_pct:.2f}%\n")


# ============================================================================
# LAYER 3: HIGH-LEVEL ANALYSIS FUNCTIONS (Composite)
# ============================================================================

def analyze_numerical_feature(values, target, feature_name,
                              group_names=None,
                              plots=['hist', 'box', 'violin', 'scatter'],
                              print_stats=True,
                              bins=50,
                              figsize=(16, 11)):
    """
    Complete numerical feature analysis with flexible options
    
    Parameters:
    -----------
    values : numpy array
        Numerical feature values
    target : numpy array
        Binary target (0/1)
    feature_name : str
        Name of feature
    group_names : list of str
        Names for groups (default: ['Stay (0)', 'Change (1)'])
    plots : list of str
        Which plots to show: 'hist', 'box', 'violin', 'scatter'
    print_stats : bool
        Whether to print statistics
    bins : int
        Number of histogram bins
    figsize : tuple
        Figure size for combined plot
    
    Returns:
    --------
    stats : dict
        Calculated statistics
    figs : list
        List of matplotlib figures
    """
    if group_names is None:
        group_names = ['Stay (0)', 'Change (1)']
    
    # 1. CLEAN DATA
    mask = ~(np.isnan(values) | np.isnan(target))
    vals = values[mask]
    tgt = target[mask]
    
    vals_0 = vals[tgt == 0]
    vals_1 = vals[tgt == 1]
    
    # 2. CALCULATE STATS
    stats = calculate_numerical_stats(vals_0, vals_1)
    
    # 3. PRINT STATS
    if print_stats:
        print_numerical_stats(stats, feature_name, group_names)
    
    # 4. CREATE PLOTS
    figs = []
    
    # Determine layout
    n_plots = len(plots)
    if n_plots == 0:
        return stats, figs
    
    if n_plots <= 2:
        nrows, ncols = 1, n_plots
        figsize = (8 * n_plots, 6)
    elif n_plots <= 4:
        nrows, ncols = 2, 2
        figsize = figsize
    else:
        nrows = (n_plots + 2) // 3
        ncols = 3
        figsize = (18, 6 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if nrows * ncols > 1 else [axes]
    
    plot_idx = 0
    
    # Plot histogram
    if 'hist' in plots:
        ax = axes[plot_idx]
        ax.hist(vals_0, bins=bins, alpha=0.6, label=group_names[0],
               color='#27ae60', edgecolor='black', linewidth=0.5)
        ax.hist(vals_1, bins=bins, alpha=0.6, label=group_names[1],
               color='#e74c3c', edgecolor='black', linewidth=0.5)
        ax.axvline(stats['group1']['mean'], color='#27ae60', linestyle='--', linewidth=2, alpha=0.8)
        ax.axvline(stats['group2']['mean'], color='#e74c3c', linestyle='--', linewidth=2, alpha=0.8)
        ax.set_xlabel(feature_name, fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'Distribution of {feature_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        plot_idx += 1
    
    # Plot boxplot
    if 'box' in plots:
        ax = axes[plot_idx]
        bp = ax.boxplot([vals_0, vals_1], labels=group_names,
                        patch_artist=True, widths=0.6, showmeans=True,
                        meanprops=dict(marker='D', markerfacecolor='yellow',
                                     markersize=8, markeredgecolor='black'))
        bp['boxes'][0].set_facecolor('#27ae60')
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor('#e74c3c')
        bp['boxes'][1].set_alpha(0.7)
        for whisker in bp['whiskers']:
            whisker.set(linewidth=1.5)
        for cap in bp['caps']:
            cap.set(linewidth=1.5)
        ax.set_ylabel(feature_name, fontsize=12, fontweight='bold')
        ax.set_title(f'{feature_name} - Boxplot', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plot_idx += 1
    
    # Plot violin
    if 'violin' in plots:
        ax = axes[plot_idx]
        parts = ax.violinplot([vals_0, vals_1], positions=[0, 1],
                            showmeans=True, showmedians=True, widths=0.7)
        colors = ['#27ae60', '#e74c3c']
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(group_names, fontsize=11)
        ax.set_ylabel(feature_name, fontsize=12, fontweight='bold')
        ax.set_title(f'{feature_name} - Violin Plot', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plot_idx += 1

    # Plot scatter
    if 'scatter' in plots:
        ax = axes[plot_idx]
        np.random.seed(42)
        jitter_0 = np.random.normal(0, 0.03, len(vals_0))
        jitter_1 = np.random.normal(1, 0.03, len(vals_1))
        ax.scatter(vals_0, jitter_0, alpha=0.15, s=20, color='#27ae60',
                label=group_names[0], edgecolors='none')
        ax.scatter(vals_1, jitter_1, alpha=0.15, s=20, color='#e74c3c',
                label=group_names[1], edgecolors='none')
        ax.set_xlabel(feature_name, fontsize=12, fontweight='bold')
        ax.set_ylabel('Target (with jitter)', fontsize=12, fontweight='bold')
        ax.set_yticks([0, 1])
        ax.set_yticklabels(group_names)
        ax.set_title(f'{feature_name} vs Target', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='upper right')
        ax.grid(alpha=0.3)
        plot_idx += 1

    # Hide unused subplots
    for i in range(plot_idx, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    figs.append(fig)

    return stats, figs

def analyze_categorical_feature(categories, target, feature_name,
                                group_names=None,
                                top_n=None,
                                plots=['count', 'rate', 'stacked'],
                                print_stats=True,
                                figsize=(18, 6)):
    """
    Complete categorical feature analysis with flexible options
    Parameters:
    -----------
    categories : numpy array
        Categorical feature values
    target : numpy array
        Binary target (0/1)
    feature_name : str
        Name of feature
    group_names : list of str
        Names for groups (default: ['Stay (0)', 'Change (1)'])
    top_n : int or None
        Show only top N categories by count
    plots : list of str
        Which plots to show: 'count', 'rate', 'stacked'
    print_stats : bool
        Whether to print statistics
    figsize : tuple
        Figure size

    Returns:
    --------
    stats_list : list of dict
        Calculated statistics
    figs : list
        List of matplotlib figures
    """
    if group_names is None:
        group_names = ['Stay (0)', 'Change (1)']

    # 1. CLEAN DATA
    mask = (categories != '') & (categories != 'nan') & (categories != 'None') & (~np.isnan(target))
    cats = categories[mask]
    tgt = target[mask]

    # 2. CALCULATE STATS
    stats_list = calculate_categorical_stats(cats, tgt, top_n)

    # 3. PRINT STATS
    if print_stats:
        print_categorical_stats(stats_list, feature_name, group_names)

    # 4. CREATE PLOTS
    figs = []

    n_plots = len(plots)
    if n_plots == 0:
        return stats_list, figs

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    # Extract data
    unique_cats = [s['category'] for s in stats_list]
    counts = [s['count'] for s in stats_list]
    change_rates = [s['group1_pct'] for s in stats_list]
    stay_counts = [s['group0_count'] for s in stats_list]
    change_counts = [s['group1_count'] for s in stats_list]

    # Prepare labels
    labels = [cat if len(cat) <= 15 else cat[:12] + '...' for cat in unique_cats]
    x_pos = np.arange(len(labels))

    # Calculate overall average
    total_count = sum(counts)
    total_change = sum(change_counts)
    overall_change = total_change / total_count * 100

    plot_idx = 0

    # Plot count distribution
    if 'count' in plots:
        ax = axes[plot_idx]
        ax.bar(x_pos, counts, color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title(f'{feature_name} - Sample Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(counts):
            ax.text(i, v + max(counts)*0.01, f'{v:,}', ha='center',
                fontsize=9, fontweight='bold')
        plot_idx += 1

    # Plot change rate
    if 'rate' in plots:
        ax = axes[plot_idx]
        bars = ax.bar(x_pos, change_rates, color='#e74c3c', alpha=0.8,
                    edgecolor='black', linewidth=1.5)
        ax.axhline(y=overall_change, color='gray', linestyle='--', linewidth=2.5,
                label=f'Overall Avg ({overall_change:.1f}%)', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Job Change Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Job Change Rate by {feature_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        # Highlight above/below average
        for i, (bar, rate) in enumerate(zip(bars, change_rates)):
            if rate > overall_change:
                bar.set_color('#c0392b')
        plot_idx += 1

    # Plot stacked bar
    if 'stacked' in plots:
        ax = axes[plot_idx]
        ax.bar(x_pos, stay_counts, label=group_names[0], color='#27ae60',
            alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.bar(x_pos, change_counts, bottom=stay_counts, label=group_names[1],
            color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title(f'{feature_name} - Target Distribution', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        plot_idx += 1

    plt.tight_layout()
    figs.append(fig)

    return stats_list, figs


def analyze_binned(values, target, bins, bin_labels, feature_name,
                    group_names=None,
                    plots=['rate', 'count'],
                    print_stats=True,
                    figsize=(15, 6)):
    """
    Analyze numerical feature by binning into ranges
    Parameters:
    -----------
    values : numpy array
        Numerical feature values
    target : numpy array
        Binary target (0/1)
    bins : list
        Bin edges
    bin_labels : list
        Labels for bins
    feature_name : str
        Name of feature
    group_names : list of str
        Names for groups
    plots : list of str
        Which plots to show: 'rate', 'count'
    print_stats : bool
        Whether to print statistics
    figsize : tuple
        Figure size

    Returns:
    --------
    stats_list : list of dict
        Statistics per bin
    figs : list
        List of figures
    """
    if group_names is None:
        group_names = ['Stay (0)', 'Change (1)']

    # 1. CLEAN DATA
    mask = ~(np.isnan(values) | np.isnan(target))
    vals = values[mask]
    tgt = target[mask]

    # 2. CALCULATE STATS
    stats_list = calculate_binned_stats(vals, tgt, bins, bin_labels)

    # 3. PRINT STATS
    if print_stats:
        print(f"\n{'='*80}")
        print(f"{feature_name.upper()} - BINNED ANALYSIS")
        print(f"{'='*80}\n")
        
        print(f"{'Range':<25} {'Count':<12} {group_names[0]+' %':<12} {group_names[1]+' %':<12}")
        print("-" * 80)
        
        for s in stats_list:
            if s['count'] > 0:
                print(f"{s['bin_label']:<25} {s['count']:<12} "
                    f"{s['group0_pct']:<12.2f} {s['group1_pct']:<12.2f}")
            else:
                print(f"{s['bin_label']:<25} {0:<12} {'N/A':<12} {'N/A':<12}")
        print()

    # 4. CREATE PLOTS
    figs = []

    n_plots = len(plots)
    if n_plots == 0:
        return stats_list, figs

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    x_pos = np.arange(len(bin_labels))
    change_rates = [s['group1_pct'] for s in stats_list]
    counts = [s['count'] for s in stats_list]

    plot_idx = 0

    # Plot change rate
    if 'rate' in plots:
        ax = axes[plot_idx]
        bars = ax.bar(x_pos, change_rates, color='#e74c3c', alpha=0.8,
                    edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(bin_labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Job Change Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Job Change Rate by {feature_name} Range', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(change_rates):
            if v > 0:
                ax.text(i, v + max(change_rates)*0.02, f'{v:.1f}%', ha='center',
                    fontsize=10, fontweight='bold')
        plot_idx += 1

    # Plot sample distribution
    if 'count' in plots:
        ax = axes[plot_idx]
        ax.bar(x_pos, counts, color='#3498db', alpha=0.8,
            edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(bin_labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
        ax.set_title(f'Sample Distribution by {feature_name}', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(counts):
            if v > 0:
                ax.text(i, v + max(counts)*0.02, f'{v:,}', ha='center',
                    fontsize=10, fontweight='bold')
        plot_idx += 1

    plt.tight_layout()
    figs.append(fig)

    return stats_list, figs


# ============================================================================
# LAYER 4: MODEL COMPARISON VISUALIZATION
# ============================================================================


def plot_training_history(loss_history, accuracy_history, figsize=(14, 5)):
    """
    Plot training loss and accuracy history
    
    Parameters:
    -----------
    loss_history : list or numpy array
        Loss values per iteration
    accuracy_history : list or numpy array
        Accuracy values per iteration
    figsize : tuple
        Figure size
    
    Returns:
    --------
    fig : matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    iterations = np.arange(len(loss_history))
    
    axes[0].plot(iterations, loss_history, color='#e74c3c', linewidth=2)
    axes[0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Loss', fontsize=12, fontweight='bold')
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(iterations, accuracy_history, color='#27ae60', linewidth=2)
    axes[1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

