import numpy as np
import matplotlib.pyplot as plt


def analysis(v, a):
    best_v_acc_epoch = [v[i][0] for i in range(len(v))]
    best_v_mf1_epoch = [v[i][1] for i in range(len(v))]
    best_a_acc_epoch = [a[i][0] for i in range(len(a))]
    best_a_mf1_epoch = [a[i][1] for i in range(len(a))]

    best_v_acc = [v[i][2] for i in range(len(v))]
    best_v_mf1 = [v[i][3] for i in range(len(v))]
    best_a_acc = [a[i][2] for i in range(len(a))]
    best_a_mf1 = [a[i][3] for i in range(len(a))]

    print("Leave-one-subject-out spilt length 30s")
    print("Selection: ACC_V+ACC_A >= Last_Best")
    print("V_ACC Mean:", np.mean(best_v_acc_epoch), "V_ACC Std:", np.std(best_v_acc_epoch))
    print("V_MF1 Mean:", np.mean(best_v_mf1_epoch), "V_MF1 Std:", np.std(best_v_mf1_epoch))
    print("A_ACC Mean:", np.mean(best_a_acc_epoch), "A_ACC Std:", np.std(best_a_acc_epoch))
    print("A_MF1 Mean:", np.mean(best_a_mf1_epoch), "A_MF1 Std:", np.std(best_a_mf1_epoch))

    print("Selection: ACC_V >= Last_Best")
    print("V_ACC Mean:", np.mean(best_v_acc), "V_ACC Std:", np.std(best_v_acc))
    print("V_MF1 Mean:", np.mean(best_v_mf1), "V_MF1 Std:", np.std(best_v_mf1))

    print("Selection: ACC_A >= Last_Best")
    print("A_ACC Mean:", np.mean(best_a_acc), "A_ACC Std:", np.std(best_a_acc))
    print("A_MF1 Mean:", np.mean(best_a_mf1), "A_MF1 Std:", np.std(best_a_mf1))


def plot_dual(acc_data1, mf1_data1, acc_data2, mf1_data2):
    data1 = [[acc_data1[i], mf1_data1[i]] for i in range(len(acc_data1))]
    data1 = sorted(data1)
    acc_data1 = [i[0] for i in data1]
    mf1_data1 = [i[1] for i in data1]

    data2 = [[acc_data2[i], mf1_data2[i]] for i in range(len(acc_data2))]
    data2 = sorted(data2)
    acc_data2 = [i[0] for i in data2]
    mf1_data2 = [i[1] for i in data2]
    # 科研绘图设置
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'Times New Roman',
        'axes.spines.right': False,
        'axes.spines.top': False
    })

    # 创建画布和双子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6), dpi=300)
    plt.subplots_adjust(wspace=0.15)  # 子图间距

    # 通用绘图函数
    def plot_dual_metrics(ax, acc_data, mf1_data, is_first):
        """在指定axes上绘制双指标对比图"""
        n_subjects = len(acc_data)
        x = np.arange(n_subjects)
        width = 0.38
        colors = plt.cm.viridis([0.3, 0.7])

        acc_bars = ax.bar(x - width / 2, acc_data, width,
                          color=colors[0], edgecolor='black', label='ACC')
        mf1_bars = ax.bar(x + width / 2, mf1_data, width,
                          color=colors[1], edgecolor='black', label='MF1')


        # 统一坐标设置
        # x = [i+0.2 for i in range(n_subjects)]
        ax.set_xticks(x)
        # ax.set_xticklabels([f'Sub {i + 1:02d}' for i in range(n_subjects)],
        #                    rotation=45, ha='right', fontsize=12)
        ax.set_yticks(np.arange(0.1, 1.0, 0.1))
        ax.set_yticklabels([f"{i:.1f}" for i in np.arange(0.1, 1.0, 0.1)])
        ax.set_ylim(0.1, 0.9)
        if is_first:
            ax.set_ylabel('Performance',  labelpad=12, fontsize=15)

        # 添加平均线
        ax.axhline(np.mean(acc_data), color=colors[0], linestyle='--',
                   linewidth=2, alpha=0.8, label='Avg ACC')
        ax.axhline(np.mean(mf1_data), color=colors[1], linestyle='--',
                   linewidth=2, alpha=0.8, label='Avg MF1')
        ax.axhline(0.5, color="grey", linestyle='-',
                   linewidth=2.5, alpha=0.5, label='Chance level')

        # 左上角标注
        if is_first:
            ax.text(0.03, 1.0, 'Cross-subject Valence',
                    transform=ax.transAxes,
                    fontsize=15, fontweight='bold',
                    color='#2d3436', alpha=0.9,
                    va='top', ha='left')
        else:
            ax.text(0.03, 1.0, 'Cross-subject Arousal',
                    transform=ax.transAxes,
                    fontsize=15, fontweight='bold',
                    color='#2d3436', alpha=0.9,
                    va='top', ha='left')

        # 网格线
        ax.grid(True, axis='y', alpha=0.2, linestyle='--')

        return acc_bars, mf1_bars

    # 绘制第一个子图
    bar1, bar2 = plot_dual_metrics(ax1, acc_data1, mf1_data1, True)

    # 绘制第二个子图
    _, _ = plot_dual_metrics(ax2, acc_data2, mf1_data2, False)

    for ax in [ax1, ax2]:
        ax.set_xticklabels(
            [f'{i}' for i in range(20)],
            ha='center',
            va='top',
            fontsize=12,
            rotation_mode='anchor',
)
        ax.tick_params(axis='x', pad=2)
    colors = plt.cm.viridis([0.3, 0.7])
    # 统一图例设置
    handles = [
        bar1[0], bar2[0],
        plt.Line2D([], [], color=colors[0], linestyle='--', linewidth=3),
        plt.Line2D([], [], color=colors[1], linestyle='--', linewidth=3),
        plt.Line2D([], [], color='grey', linestyle='-', linewidth=3)]

    labels = ['ACC', 'MF1', 'Avg ACC', 'Avg MF1', 'Chance Level']

    fig.legend(handles, labels,
               ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0),
               loc='upper center',
               fontsize=15)
    plt.tight_layout(pad=3)
    plt.savefig('performance_plot1.pdf', dpi=300)


def plot(acc_data, mf1_data):
    data = [[acc_data[i], mf1_data[i]] for i in range(len(acc_data))]
    data = sorted(data)
    acc_data = [i[0] for i in data]
    mf1_data = [i[1] for i in data]
    print(np.mean(acc_data), np.mean(mf1_data))
    # 科研绘图设置
    plt.rcParams.update({
      'font.size': 12,
      'font.family': 'Times New Roman',
      'axes.spines.right': False,
      'axes.spines.top': False
    })

    # 创建画布
    fig, ax = plt.subplots(figsize=(15, 5), dpi=300)

    # 坐标参数计算
    n_subjects = len(acc_data)
    x = np.arange(n_subjects)  # 受试者位置坐标
    width = 0.35  # 柱宽

    # 颜色方案
    # colors = ['#1f77b4', '#ff7f0e']  # 双色配色
    colors = plt.cm.viridis([0.3, 0.7])

    # 绘制柱状图
    acc_bars = ax.bar(x - width / 2, acc_data, width,
                   color=colors[0], edgecolor='black', label='ACC')
    mf1_bars = ax.bar(x + width / 2, mf1_data, width,
                   color=colors[1], edgecolor='black', label='MF1')

    # 添加平均线
    ax.axhline(np.mean(acc_data), color=colors[0], linestyle='--',
               linewidth=2, alpha=0.8, label='ACC Mean')
    ax.axhline(np.mean(mf1_data), color=colors[1], linestyle='--',
               linewidth=2, alpha=0.8, label='MF1 Mean')
    ax.axhline(0.5, color="grey", linestyle='-',
               linewidth=2.5, alpha=0.5, label='Chance level')

    # # 坐标轴设置
    ax.set_xticks(x)
    ax.set_xticklabels([f'Sub {i + 1:02d}' for i in range(n_subjects)], rotation=45)

    ax.set_yticks(np.arange(0.0, 0.9, 0.1))  # 0.1-0.8，间隔0.1
    ax.set_yticklabels([f"{i:.1f}" for i in np.arange(0.0, 0.9, 0.1)])

    ax.set_ylabel('Performance (%)', fontweight='bold')
    ax.text(x=0.03, y=1.0, s='Cross-subject Arousal',  # 坐标位置微调
            transform=ax.transAxes,  # 使用轴坐标系
            fontsize=15,
            fontweight='bold',
            color='black',  # 深灰色
            alpha=1,
            va='top', ha='left')  # 对齐方式

    # 增强型图例（显式关联所有元素）
    handles = [acc_bars[0], mf1_bars[0],
               plt.Line2D([], [], color=colors[0], linestyle='--', linewidth=3),
               plt.Line2D([], [], color=colors[1], linestyle='--', linewidth=3),
               plt.Line2D([], [], color='grey', linestyle='-', linewidth=3)]
    labels = ['ACC', 'MF1', 'ACC Mean', 'MF1 Mean', 'Chance Level']
    ax.legend(handles=handles, labels=labels,
              ncol=5, frameon=False,
              bbox_to_anchor=(0.5, 1.05),
              loc='upper center',
              fontsize=15)

    # 辅助元素优化
    ax.grid(True, axis='y', alpha=0.1, linestyle='--')
    plt.tight_layout(pad=2)
    plt.savefig('performance_plot.png', bbox_inches='tight', dpi=300)


def compute_acc_mf1(v, a):
    best_v_acc = [v[i][2] for i in range(len(v))]
    best_v_mf1 = [v[i][3] for i in range(len(v))]
    best_a_acc = [a[i][2] for i in range(len(a))]
    best_a_mf1 = [a[i][3] for i in range(len(a))]
    return best_v_acc, best_v_mf1, best_a_acc, best_a_mf1



if __name__ == '__main__':
    all_modal_loso_arousal = [[0.7435897435897436, 0.7350543478260869, 0.7435897435897436, 0.7393048128342246], [0.75, 0.7252747252747251, 0.775, 0.7484276729559749], [0.6216216216216216, 0.38333333333333336, 0.6486486486486487, 0.6444937176644494], [0.8823529411764706, 0.46875, 0.8823529411764706, 0.6018735362997658], [0.7096774193548387, 0.41509433962264153, 0.7741935483870968, 0.6198439241917503], [0.6410256410256411, 0.4495967741935484, 0.7435897435897436, 0.5647321428571429], [0.8620689655172413, 0.46296296296296297, 0.8620689655172413, 0.6847826086956521], [0.625, 0.5423340961098397, 0.675, 0.6218181818181818], [0.7, 0.4117647058823529, 0.75, 0.7333333333333334], [0.8, 0.7916666666666667, 0.8, 0.7916666666666667], [0.7027027027027027, 0.5799793601651188, 0.7027027027027027, 0.6476190476190475], [0.6, 0.42652329749103945, 0.625, 0.5157384987893463], [0.6666666666666666, 0.6666666666666666, 0.6666666666666666, 0.6666666666666666], [0.675, 0.6033562166285279, 0.675, 0.6218181818181817], [0.6410256410256411, 0.5568181818181818, 0.6666666666666666, 0.6173584905660376], [0.625, 0.48231233822260566, 0.625, 0.5943204868154158], [0.7567567567567568, 0.7281632653061225, 0.7567567567567568, 0.7281632653061225], [0.7741935483870968, 0.7741935483870969, 0.7741935483870968, 0.7741935483870969], [0.6285714285714286, 0.6273546273546273, 0.6285714285714286, 0.6273546273546273], [0.5428571428571428, 0.5104895104895104, 0.6, 0.5833333333333333]]
    all_modal_loso_valence = [[0.5897435897435898, 0.5894736842105264, 0.6666666666666666, 0.6657877389584705], [0.75, 0.7474747474747475, 0.75, 0.7474747474747475], [0.5405405405405406, 0.3508771929824562, 0.5405405405405406, 0.5391941391941393], [0.5294117647058824, 0.3461538461538462, 0.6176470588235294, 0.5296442687747036], [0.5806451612903226, 0.5643243243243243, 0.6774193548387096, 0.6743697478991597], [0.5897435897435898, 0.3709677419354839, 0.6153846153846154, 0.5894736842105264], [0.6206896551724138, 0.3829787234042554, 0.6896551724137931, 0.6477732793522266], [0.55, 0.4642857142857143, 0.575, 0.5054945054945055], [0.725, 0.7248280175109443, 0.725, 0.7248280175109443], [0.6, 0.5238095238095238, 0.65, 0.5833333333333334], [0.6486486486486487, 0.39344262295081966, 0.6486486486486487, 0.5595238095238095], [0.7, 0.6428571428571428, 0.7, 0.6428571428571428], [0.7333333333333333, 0.7321428571428572, 0.8, 0.7999999999999999], [0.55, 0.53125, 0.675, 0.6228786926461345], [0.6666666666666666, 0.6657877389584707, 0.6666666666666666, 0.6657877389584707], [0.575, 0.5248078266946192, 0.575, 0.5615731785944552], [0.5945945945945946, 0.5945945945945946, 0.6756756756756757, 0.6552795031055902], [0.5806451612903226, 0.5507246376811594, 0.6129032258064516, 0.6125], [0.7428571428571429, 0.742857142857143, 0.7714285714285715, 0.769736842105263], [0.6, 0.5996732026143792, 0.6285714285714286, 0.6273546273546273]]

    va, vm, aa, am = compute_acc_mf1(all_modal_loso_valence, all_modal_loso_arousal)
    # analysis(all_modal_loso_valence, all_modal_loso_arousal)
    # plot(va, vm)
    plot_dual(va, vm, aa, am)