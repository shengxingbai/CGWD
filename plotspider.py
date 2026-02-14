import matplotlib.pyplot as plt
import numpy as np

# 1. 准备数据
categories = ['0', '0.1', '0.2', '0.3', '0.4', '0.5']
budget =     [5964, 13881, 38330, 31428, 18526, 14375]
actual =     [5923, 10294, 35194, 18526, 12845, 11041]
n = len(categories)

# 2. 分离原始角度（用于标签）和扩展角度（用于绘图闭合）
angles_orig = np.linspace(0, 2 * np.pi, n, endpoint=False)  # 原始6个角度
angles_ext = np.concatenate((angles_orig, [angles_orig[0]]))  # 扩展成7个用于闭合
budget_ext = np.concatenate((budget, [budget[0]]))
actual_ext = np.concatenate((actual, [actual[0]]))

# 3. 绘制雷达图
plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)

ax.plot(angles_ext, budget_ext, 'o-', color='blue', label='CCGC')
ax.fill(angles_ext, budget_ext, color='blue', alpha=0.2)
ax.plot(angles_ext, actual_ext, 'o-', color='green', label='CGWD')
ax.fill(angles_ext, actual_ext, color='green', alpha=0.4)

# 4. 用原始角度设置标签（关键修复！）
ax.set_thetagrids(angles_orig * 180 / np.pi, categories)
ax.set_rlim(0, 40000)
ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
plt.title('')

plt.show()