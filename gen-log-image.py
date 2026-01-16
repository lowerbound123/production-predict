import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'Noto Serif CJK JP'
plt.rcParams['figure.figsize'] = (20, 14)
plt.rcParams['font.size'] = 10

def load_and_prepare_data(csv_file, downsample_ratio=100):
    """
    加载CSV数据并进行下采样
    
    Args:
        csv_file: CSV文件路径
        downsample_ratio: 下采样比例（每隔N个点取一个）
    """
    print(f"加载数据文件: {csv_file}")
    df = pd.read_csv(csv_file)
    
    print(f"✓ 原始数据: {len(df)} 条记录")
    
    # 下采样
    df_sampled = df.iloc[::downsample_ratio].reset_index(drop=True)
    print(f"✓ 下采样后: {len(df_sampled)} 条记录 (采样比例: 1/{downsample_ratio})")
    
    return df, df_sampled

def plot_main_dashboard(df, output_dir='./'):
    """创建主训练仪表板"""
    
    fig = plt.figure(figsize=(22, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    steps = df['step'].values
    
    # ============ 第一行：损失相关 ============
    # 1. 批次损失
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(steps, df['loss'], 'b-', linewidth=1.5, alpha=0.7)
    ax1.fill_between(steps, df['loss'], alpha=0.2, color='blue')
    ax1.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Loss Value', fontsize=11, fontweight='bold')
    ax1.set_title('Batch Loss (每个批次的损失)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. 平均损失
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(steps, df['avg_loss'], 'r-', linewidth=2.5)
    ax2.fill_between(steps, df['avg_loss'], alpha=0.2, color='red')
    ax2.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Average Loss', fontsize=11, fontweight='bold')
    ax2.set_title('Average Loss (累计平均损失)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. 损失对比
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(steps, df['loss'], 'b-', linewidth=1, alpha=0.5, label='Batch Loss')
    ax3.plot(steps, df['avg_loss'], 'r-', linewidth=2.5, label='Average Loss')
    ax3.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Loss Value', fontsize=11, fontweight='bold')
    ax3.set_title('Loss Comparison', fontsize=12, fontweight='bold')
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # ============ 第二行：得分相关 ============
    # 4. 正样本得分
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(steps, df['score_pos'], 'g-', linewidth=2, marker='o', markersize=2, alpha=0.7)
    ax4.fill_between(steps, df['score_pos'], alpha=0.2, color='green')
    ax4.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Score Value', fontsize=11, fontweight='bold')
    ax4.set_title('Positive Score (正样本相似度)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. 负样本得分
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(steps, df['score_neg'], 'orange', linewidth=2, marker='s', markersize=2, alpha=0.7)
    ax5.fill_between(steps, df['score_neg'], alpha=0.2, color='orange')
    ax5.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Score Value', fontsize=11, fontweight='bold')
    ax5.set_title('Negative Score (负样本相似度)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. 正负样本对比（关键指标）
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(steps, df['score_pos'], 'g-', linewidth=2.5, label='Positive (正样本)', alpha=0.8)
    ax6.plot(steps, df['score_neg'], 'orange', linewidth=2.5, label='Negative (负样本)', alpha=0.8)
    ax6.fill_between(steps, df['score_pos'], df['score_neg'], alpha=0.15, color='gray', label='Margin Gap')
    ax6.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Score Value', fontsize=11, fontweight='bold')
    ax6.set_title('Score Margin (得分间隔)', fontsize=12, fontweight='bold')
    ax6.legend(loc='best', fontsize=10)
    ax6.grid(True, alpha=0.3)
    
    # ============ 第三行：关键指标 ============
    # 7. 得分差（最重要的指标）
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(steps, df['score_gap'], 'purple', linewidth=2.5, marker='D', markersize=2)
    ax7.fill_between(steps, df['score_gap'], alpha=0.3, color='purple')
    ax7.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Score Gap', fontsize=11, fontweight='bold')
    ax7.set_title('Score Gap (正负样本差值) 关键指标', fontsize=12, fontweight='bold', color='purple')
    ax7.grid(True, alpha=0.3)
    
    # 8. 损失与得分差的关系
    ax8 = fig.add_subplot(gs[2, 1])
    ax8_twin = ax8.twinx()
    
    line1 = ax8.plot(steps, df['avg_loss'], 'r-', linewidth=2.5, label='Avg Loss')
    line2 = ax8_twin.plot(steps, df['score_gap'], 'purple', linewidth=2.5, label='Score Gap')
    
    ax8.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax8.set_ylabel('Average Loss', fontsize=11, fontweight='bold', color='red')
    ax8_twin.set_ylabel('Score Gap', fontsize=11, fontweight='bold', color='purple')
    ax8.set_title('Loss vs Score Gap (损失与间隔关系)', fontsize=12, fontweight='bold')
    ax8.tick_params(axis='y', labelcolor='red')
    ax8_twin.tick_params(axis='y', labelcolor='purple')
    ax8.grid(True, alpha=0.3)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax8.legend(lines, labels, loc='upper left', fontsize=10)
    
    # 9. 统计信息面板
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    
    stats_text = f"""
    📊 Training Statistics
    {'='*45}
    
    📈 Training Progress:
    ├─ Total Steps: {steps[-1]:,}
    ├─ Total Batches: {len(df):,}
    └─ Avg Loss (Final): {df['avg_loss'].iloc[-1]:.6f}
    
    📉 Loss Metrics:
    ├─ Initial Loss: {df['loss'].iloc[0]:.6f}
    ├─ Final Loss: {df['loss'].iloc[-1]:.6f}
    ├─ Min Loss: {df['loss'].min():.6f}
    ├─ Max Loss: {df['loss'].max():.6f}
    └─ Loss Reduction: {(df['loss'].iloc[0] - df['loss'].iloc[-1]):.6f}
       ({(1 - df['loss'].iloc[-1]/df['loss'].iloc[0])*100:.1f}%)
    
    🎯 Score Metrics:
    ├─ Avg Positive Score: {df['score_pos'].mean():.2f}
    ├─ Avg Negative Score: {df['score_neg'].mean():.2f}
    ├─ Avg Score Gap: {df['score_gap'].mean():.2f}
    ├─ Max Score Gap: {df['score_gap'].max():.2f}
    └─ Min Score Gap: {df['score_gap'].min():.2f}
    
    📈 Trend Analysis:
    ├─ Loss: {'↓ Decreasing ✓' if df['avg_loss'].iloc[-1] < df['avg_loss'].iloc[0] else '↑ Increasing ✗'}
    ├─ Gap: {'↑ Increasing ✓' if df['score_gap'].iloc[-1] > df['score_gap'].iloc[0] else '↓ Decreasing ✗'}
    └─ Status: {'✓ Converging' if df['avg_loss'].iloc[-1] < df['avg_loss'].iloc[0] else '✗ Diverging'}
    """
    
    ax9.text(0.05, 0.95, stats_text, transform=ax9.transAxes, 
            fontsize=9.5, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, pad=1))
    
    plt.suptitle('ColBERT Training Metrics Dashboard', 
                fontsize=18, fontweight='bold', y=0.995)
    
    plt.savefig(f'{output_dir}/01_training_dashboard.png', dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {output_dir}/01_training_dashboard.png")
    plt.close()

def plot_loss_analysis(df, output_dir='./'):
    """详细的损失分析"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    steps = df['step'].values
    
    # 1. 损失分布直方图
    axes[0, 0].hist(df['loss'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(df['loss'].mean(), color='red', linestyle='--', linewidth=2.5, 
                       label=f'Mean: {df["loss"].mean():.4f}')
    axes[0, 0].axvline(df['loss'].median(), color='green', linestyle='--', linewidth=2.5, 
                       label=f'Median: {df["loss"].median():.4f}')
    axes[0, 0].set_xlabel('Loss Value', fontweight='bold', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontweight='bold', fontsize=11)
    axes[0, 0].set_title('Loss Distribution (损失分布)', fontweight='bold', fontsize=12)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 损失变化率
    loss_diff = np.diff(df['avg_loss'].values)
    axes[0, 1].plot(steps[1:], loss_diff, 'b-', linewidth=1.5, alpha=0.7)
    axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[0, 1].fill_between(steps[1:], loss_diff, alpha=0.2, color='blue')
    axes[0, 1].set_xlabel('Training Step', fontweight='bold', fontsize=11)
    axes[0, 1].set_ylabel('Loss Change (ΔLoss)', fontweight='bold', fontsize=11)
    axes[0, 1].set_title('Loss Change Rate (损失变化率)', fontweight='bold', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 对数尺度的损失曲线
    axes[1, 0].semilogy(steps, df['avg_loss'], 'r-', linewidth=2.5, label='Average Loss')
    axes[1, 0].semilogy(steps, df['loss'], 'b-', linewidth=1, alpha=0.5, label='Batch Loss')
    axes[1, 0].set_xlabel('Training Step', fontweight='bold', fontsize=11)
    axes[1, 0].set_ylabel('Loss Value (log scale)', fontweight='bold', fontsize=11)
    axes[1, 0].set_title('Loss Convergence (对数尺度)', fontweight='bold', fontsize=12)
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3, which='both')
    
    # 4. 滑动平均
    window = max(10, len(df) // 100)
    df['loss_smooth'] = df['loss'].rolling(window=window, center=True).mean()
    
    axes[1, 1].plot(steps, df['loss'], 'b-', alpha=0.3, linewidth=1, label='Raw Loss')
    axes[1, 1].plot(steps, df['loss_smooth'], 'b-', linewidth=2.5, label=f'Smoothed (window={window})')
    axes[1, 1].set_xlabel('Training Step', fontweight='bold', fontsize=11)
    axes[1, 1].set_ylabel('Loss Value', fontweight='bold', fontsize=11)
    axes[1, 1].set_title('Loss Smoothing (损失平滑)', fontweight='bold', fontsize=12)
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_loss_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {output_dir}/02_loss_analysis.png")
    plt.close()

def plot_score_analysis(df, output_dir='./'):
    """详细的得分分析"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    steps = df['step'].values
    
    # 1. 得分差分布
    axes[0, 0].hist(df['score_gap'], bins=50, color='mediumpurple', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(df['score_gap'].mean(), color='red', linestyle='--', linewidth=2.5, 
                       label=f'Mean: {df["score_gap"].mean():.2f}')
    axes[0, 0].set_xlabel('Score Gap Value', fontweight='bold', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontweight='bold', fontsize=11)
    axes[0, 0].set_title('Score Gap Distribution (得分差分布)', fontweight='bold', fontsize=12)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 得分差增长趋势
    axes[0, 1].plot(steps, df['score_gap'], 'purple', linewidth=2, label='Score Gap')
    # 添加趋势线
    z = np.polyfit(steps, df['score_gap'], 2)
    p = np.poly1d(z)
    axes[0, 1].plot(steps, p(steps), 'r--', linewidth=2.5, alpha=0.7, label='Trend')
    axes[0, 1].set_xlabel('Training Step', fontweight='bold', fontsize=11)
    axes[0, 1].set_ylabel('Score Gap', fontweight='bold', fontsize=11)
    axes[0, 1].set_title('Score Gap Trend (得分差趋势)', fontweight='bold', fontsize=12)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 正负样本得分分布对比
    axes[1, 0].hist(df['score_pos'], bins=50, alpha=0.6, color='green', label='Positive', edgecolor='black')
    axes[1, 0].hist(df['score_neg'], bins=50, alpha=0.6, color='orange', label='Negative', edgecolor='black')
    axes[1, 0].set_xlabel('Score Value', fontweight='bold', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontweight='bold', fontsize=11)
    axes[1, 0].set_title('Score Distribution Comparison (得分分布对比)', fontweight='bold', fontsize=12)
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 得分间隔（Margin）
    margin = df['score_pos'] - df['score_neg']
    axes[1, 1].plot(steps, margin, 'darkgreen', linewidth=2, label='Margin (Pos - Neg)')
    axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1, 1].fill_between(steps, margin, alpha=0.2, color='green')
    axes[1, 1].set_xlabel('Training Step', fontweight='bold', fontsize=11)
    axes[1, 1].set_ylabel('Margin Value', fontweight='bold', fontsize=11)
    axes[1, 1].set_title('Score Margin (得分间隔)', fontweight='bold', fontsize=12)
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_score_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {output_dir}/03_score_analysis.png")
    plt.close()

def plot_convergence_analysis(df, output_dir='./'):
    """收敛性分析"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    steps = df['step'].values
    
    # 1. 分阶段性能对比
    n_stages = 5
    stage_size = len(df) // n_stages
    stage_names = [f'Stage {i+1}' for i in range(n_stages)]
    
    stage_losses = []
    stage_gaps = []
    stage_pos_scores = []
    stage_neg_scores = []
    
    for i in range(n_stages):
        start_idx = i * stage_size
        end_idx = (i + 1) * stage_size if i < n_stages - 1 else len(df)
        stage_losses.append(df['avg_loss'].iloc[start_idx:end_idx].mean())
        stage_gaps.append(df['score_gap'].iloc[start_idx:end_idx].mean())
        stage_pos_scores.append(df['score_pos'].iloc[start_idx:end_idx].mean())
        stage_neg_scores.append(df['score_neg'].iloc[start_idx:end_idx].mean())
    
    x_pos = np.arange(len(stage_names))
    width = 0.2
    
    axes[0, 0].bar(x_pos - width/2, stage_losses, width, label='Avg Loss', color='skyblue', alpha=0.8)
    axes[0, 0].bar(x_pos + width/2, stage_gaps, width, label='Avg Gap', color='mediumpurple', alpha=0.8)
    axes[0, 0].set_xlabel('Training Stage', fontweight='bold', fontsize=11)
    axes[0, 0].set_ylabel('Value', fontweight='bold', fontsize=11)
    axes[0, 0].set_title('Performance by Stage (分阶段性能)', fontweight='bold', fontsize=12)
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(stage_names)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 2. 正负样本得分变化
    axes[0, 1].plot(steps, stage_pos_scores, 'go-', linewidth=2.5, markersize=8, label='Positive Avg')
    axes[0, 1].plot(steps, stage_neg_scores, 'o-', color='orange', linewidth=2.5, markersize=8, label='Negative Avg')
    axes[0, 1].set_xlabel('Training Stage', fontweight='bold', fontsize=11)
    axes[0, 1].set_ylabel('Average Score', fontweight='bold', fontsize=11)
    axes[0, 1].set_title('Score Evolution (得分演变)', fontweight='bold', fontsize=12)
    axes[0, 1].set_xticks(range(n_stages))
    axes[0, 1].set_xticklabels(stage_names)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 损失递减曲线
    axes[1, 0].plot(range(n_stages), stage_losses, 'ro-', linewidth=2.5, markersize=10)
    axes[1, 0].set_xlabel('Training Stage', fontweight='bold', fontsize=11)
    axes[1, 0].set_ylabel('Average Loss', fontweight='bold', fontsize=11)
    axes[1, 0].set_title('Loss Reduction (损失递减)', fontweight='bold', fontsize=12)
    axes[1, 0].set_xticks(range(n_stages))
    axes[1, 0].set_xticklabels(stage_names)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 得分差增长曲线
    axes[1, 1].plot(range(n_stages), stage_gaps, 'mo-', linewidth=2.5, markersize=10)
    axes[1, 1].set_xlabel('Training Stage', fontweight='bold', fontsize=11)
    axes[1, 1].set_ylabel('Average Score Gap', fontweight='bold', fontsize=11)
    axes[1, 1].set_title('Gap Increase (得分差增长)', fontweight='bold', fontsize=12)
    axes[1, 1].set_xticks(range(n_stages))
    axes[1, 1].set_xticklabels(stage_names)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_convergence_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {output_dir}/04_convergence_analysis.png")
    plt.close()

def plot_training_summary(df, output_dir='./'):
    """训练总结可视化"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    steps = df['step'].values
    
    # 1. 关键指标时间序列
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    
    line1 = ax1.plot(steps, df['avg_loss'], 'r-', linewidth=2.5, label='Avg Loss')
    line2 = ax1_twin.plot(steps, df['score_gap'], 'purple', linewidth=2.5, label='Score Gap')
    line3 = ax1_twin.plot(steps, df['score_pos'] - df['score_neg'], 'g--', linewidth=2, alpha=0.7, label='Margin')
    
    ax1.set_xlabel('Training Step', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Average Loss', fontweight='bold', fontsize=11, color='red')
    ax1_twin.set_ylabel('Score Metrics', fontweight='bold', fontsize=11, color='purple')
    ax1.set_title('Key Metrics Over Time (关键指标时间序列)', fontweight='bold', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='red')
    ax1_twin.tick_params(axis='y', labelcolor='purple')
    ax1.grid(True, alpha=0.3)
    
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=10)
    
    # 2. 性能指标热力图
    ax2 = axes[0, 1]
    metrics_data = np.array([
        [df['loss'].min(), df['loss'].max(), df['loss'].mean()],
        [df['score_gap'].min(), df['score_gap'].max(), df['score_gap'].mean()],
        [df['score_pos'].min(), df['score_pos'].max(), df['score_pos'].mean()],
        [df['score_neg'].min(), df['score_neg'].max(), df['score_neg'].mean()]
    ])
    
    im = ax2.imshow(metrics_data, cmap='RdYlGn', aspect='auto')
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(['Min', 'Max', 'Mean'], fontsize=10)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(['Loss', 'Gap', 'Pos Score', 'Neg Score'], fontsize=10)
    ax2.set_title('Metrics Summary Heatmap (指标热力图)', fontweight='bold', fontsize=12)
    
    for i in range(4):
        for j in range(3):
            text = ax2.text(j, i, f'{metrics_data[i, j]:.2f}',
                          ha="center", va="center", color="black", fontweight='bold', fontsize=9)
    
    plt.colorbar(im, ax=ax2)
    
    # 3. 批次损失 vs 平均损失
    ax3 = axes[1, 0]
    ax3.scatter(df['loss'], df['avg_loss'], alpha=0.5, s=20, c=steps, cmap='viridis')
    ax3.plot([df['loss'].min(), df['loss'].max()], [df['loss'].min(), df['loss'].max()], 
            'r--', linewidth=2, label='y=x')
    ax3.set_xlabel('Batch Loss', fontweight='bold', fontsize=11)
    ax3.set_ylabel('Average Loss', fontweight='bold', fontsize=11)
    ax3.set_title('Batch Loss vs Average Loss (批次损失 vs 平均损失)', fontweight='bold', fontsize=12)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. 得分差 vs 损失
    ax4 = axes[1, 1]
    scatter = ax4.scatter(df['avg_loss'], df['score_gap'], alpha=0.5, s=20, c=steps, cmap='viridis')
    ax4.set_xlabel('Average Loss', fontweight='bold', fontsize=11)
    ax4.set_ylabel('Score Gap', fontweight='bold', fontsize=11)
    ax4.set_title('Loss vs Score Gap Correlation (损失与间隔相关性)', fontweight='bold', fontsize=12)
    ax4.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Training Step', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_training_summary.png', dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {output_dir}/05_training_summary.png")
    plt.close()

def print_detailed_report(df_full):
    """打印详细的训练报告"""
    
    print("\n" + "="*80)
    print("ColBERT Training Detailed Report".center(80))
    print("="*80)
    
    print(f"\n📊 Training Progress:")
    print(f"  ├─ Total Steps: {df_full['step'].iloc[-1]:,}")
    print(f"  ├─ Total Batches: {len(df_full):,}")
    print(f"  └─ Training Completed: Yes ✓")
    
    print(f"\n📉 Loss Analysis:")
    print(f"  ├─ Initial Batch Loss: {df_full['loss'].iloc[0]:.6f}")
    print(f"  ├─ Final Batch Loss: {df_full['loss'].iloc[-1]:.6f}")
    print(f"  ├─ Loss Reduction: {(df_full['loss'].iloc[0] - df_full['loss'].iloc[-1]):.6f}")
    print(f"  │  ({(1 - df_full['loss'].iloc[-1]/df_full['loss'].iloc[0])*100:.2f}% reduction)")
    print(f"  ├─ Min Loss: {df_full['loss'].min():.6f}")
    print(f"  ├─ Max Loss: {df_full['loss'].max():.6f}")
    print(f"  ├─ Mean Loss: {df_full['loss'].mean():.6f}")
    print(f"  ├─ Std Dev: {df_full['loss'].std():.6f}")
    print(f"  ├─ Initial Avg Loss: {df_full['avg_loss'].iloc[0]:.6f}")
    print(f"  └─ Final Avg Loss: {df_full['avg_loss'].iloc[-1]:.6f}")
    
    print(f"\n🎯 Score Analysis (ColBERT Triplet Learning):")
    print(f"  ├─ Positive Scores (与正样本相似度):")
    print(f"  │  ├─ Mean: {df_full['score_pos'].mean():.2f}")
    print(f"  │  ├─ Min: {df_full['score_pos'].min():.2f}")
    print(f"  │  ├─ Max: {df_full['score_pos'].max():.2f}")
    print(f"  │  └─ Std: {df_full['score_pos'].std():.2f}")
    print(f"  ├─ Negative Scores (与负样本相似度):")
    print(f"  │  ├─ Mean: {df_full['score_neg'].mean():.2f}")
    print(f"  │  ├─ Min: {df_full['score_neg'].min():.2f}")
    print(f"  │  ├─ Max: {df_full['score_neg'].max():.2f}")
    print(f"  │  └─ Std: {df_full['score_neg'].std():.2f}")
    print(f"  └─ Score Gap (正负样本差值 ⭐ 关键指标):")
    print(f"     ├─ Mean: {df_full['score_gap'].mean():.2f}")
    print(f"     ├─ Min: {df_full['score_gap'].min():.2f}")
    print(f"     ├─ Max: {df_full['score_gap'].max():.2f}")
    print(f"     ├─ Std: {df_full['score_gap'].std():.2f}")
    print(f"     └─ Trend: {'↑ Increasing ✓' if df_full['score_gap'].iloc[-1] > df_full['score_gap'].iloc[0] else '↓ Decreasing ✗'}")
    
    print(f"\n📈 Training Quality Metrics:")
    margin = df_full['score_pos'] - df_full['score_neg']
    print(f"  ├─ Margin (Pos - Neg):")
    print(f"  │  ├─ Mean: {margin.mean():.2f}")
    print(f"  │  ├─ Min: {margin.min():.2f}")
    print(f"  │  └─ Max: {margin.max():.2f}")
    print(f"  ├─ Positive Score Trend: {'↑ Increasing ✓' if df_full['score_pos'].iloc[-1] > df_full['score_pos'].iloc[0] else '↓ Decreasing ✗'}")
    print(f"  ├─ Negative Score Trend: {'↓ Decreasing ✓' if df_full['score_neg'].iloc[-1] < df_full['score_neg'].iloc[0] else '↑ Increasing ✗'}")
    print(f"  └─ Loss Trend: {'↓ Decreasing ✓' if df_full['avg_loss'].iloc[-1] < df_full['avg_loss'].iloc[0] else '↑ Increasing ✗'}")
    
    print(f"\n✅ Model Training Status:")
    converging = df_full['avg_loss'].iloc[-1] < df_full['avg_loss'].iloc[0]
    gap_increasing = df_full['score_gap'].iloc[-1] > df_full['score_gap'].iloc[0]
    
    if converging and gap_increasing:
        print(f"  ✓ Model is converging well!")
        print(f"  ✓ Loss decreasing and score gap increasing")
        print(f"  ✓ Training is successful!")
    elif converging:
        print(f"  ✓ Loss is decreasing")
        print(f"  ⚠ Score gap trend needs attention")
    else:
        print(f"  ✗ Loss is not decreasing")
        print(f"  ✗ Model may not be converging properly")
    
    print("\n" + "="*80 + "\n")

def main(csv_file, output_dir='./', downsample_ratio=100):
    """主函数"""
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    df_full, df = load_and_prepare_data(csv_file, downsample_ratio)
    
    # 打印详细报告
    print_detailed_report(df_full)
    
    # 生成可视化
    print("📊 生成可视化图表...")
    plot_main_dashboard(df, output_dir)
    plot_loss_analysis(df, output_dir)
    plot_score_analysis(df, output_dir)
    plot_convergence_analysis(df, output_dir)
    plot_training_summary(df, output_dir)
    
    # 保存采样数据
    csv_path = f'{output_dir}/training_metrics_sampled.csv'
    df.to_csv(csv_path, index=False)
    print(f"✓ 采样数据已保存到: {csv_path}")
    
    print(f"\n✅ 所有图表已生成到: {output_dir}/")
    print(f"   - 01_training_dashboard.png (主仪表板)")
    print(f"   - 02_loss_analysis.png (损失分析)")
    print(f"   - 03_score_analysis.png (得分分析)")
    print(f"   - 04_convergence_analysis.png (收敛性分析)")
    print(f"   - 05_training_summary.png (训练总结)")

if __name__ == "__main__":
    # 使用示例
    csv_file = "training_metrics.csv"
    output_dir = "./training_plots"
    
    # downsample_ratio: 下采样比例（每隔N个点取一个）
    # 300000 / 100 = 3000 个点
    main(csv_file, output_dir, downsample_ratio=100)
