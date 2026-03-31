'''
@Author: WANG Maonan
@Date: 2024-05-29 17:27:13
@Description: 对 SNIR 进行可视化
@LastEditTime: 2024-05-29 18:45:01
'''
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from pathlib import Path


def render_map(
        x_min, y_min, x_max, y_max, resolution, grid_z,
        trajectories, goal_points, speed, snir_threshold,
    img_path,
    background_img_path=None
) -> None:
    fig, ax = plt.subplots()

    start_points = []  # 乘客起点
    end_points = []  # 乘客终点
    for start, end in goal_points:
        start_points.append(start)
        end_points.append(end)
    # 实际长和宽分别为x_max y_max，总的格子数为x_max/resolution
    # 小格边长为resolution，大格边长为scale。大格的值=大格中所有格子的均值
    new_grid_z = generate_new_grid_z(0, 0, x_max, y_max, resolution, grid_z, scale=speed, snir_threshold=snir_threshold) # 匹配UAM每一步飞行的距离
    # fined_grid_z = generate_new_grid_z(0, 0, x_max, y_max, resolution, grid_z, scale=100, snir_threshold=snir_threshold) # 更细节的map

    has_background = background_img_path is not None and Path(background_img_path).exists()
    if has_background:
        bg_img = plt.imread(background_img_path)
        ax.imshow(
            bg_img,
            extent=(x_min, x_max, y_min, y_max),
            origin='lower',
            zorder=0,
            alpha=0.7,
        )

    snir_alpha = 0.5 if has_background else 0.7
    plot_snir_map(ax, 0, 0, x_max, y_max, snir_threshold, new_grid_z, alpha=snir_alpha)  # 绘制 SNIR
    # plot_snir_binary(ax, 0, 0, resolution, new_grid_z, snir_min) # 绘制 SNIR 的二值图

    plot_trajectories(ax, trajectories, end_points=end_points)  # 绘制 aircraft 的轨迹
    plot_goal_points(ax, start_points, color='#1e90ff', marker=">", point_type="S")  # 绘制乘客起点
    plot_goal_points(ax, end_points, color='#1e90ff', marker="o", point_type="D")  # 绘制乘客终点

    # 保存图像
    plt.savefig(img_path, dpi=300, bbox_inches='tight')

    # 显示图像
    plt.show()


def generate_new_grid_z(x_min, y_min, x_max, y_max, resolution, grid_z, scale=320, snir_threshold=-17):
    _x_max, _y_max = int((x_max - x_min) // resolution), int((y_max - y_min) // resolution) # 长和宽分别有多少个小格
    # 合并小格作为一个大格
    large_grid = int((scale) / resolution)  # 一个大格里包含多少个小格，大格的边长/小格的边长=scale/resolution
    new_grid_z = np.zeros((_x_max, _y_max))

    for x in range(0, _x_max, large_grid):
        for y in range(0, _y_max, large_grid):
            snir = []
            for k in range(x, x + large_grid):
                for l in range(y, y + large_grid):
                    if k < _x_max and l < _y_max:
                        snir.append(grid_z[k, l])
            mean_snir = np.nanmean(snir)
            min_snir = np.nanmin(grid_z)
            if mean_snir < snir_threshold:
                mean_snir = snir_threshold
            if x + large_grid < _x_max and y + large_grid < _y_max:
                new_grid_z[x:x + large_grid, y:y + large_grid] = mean_snir
            elif x + large_grid < _x_max and y + large_grid >= _y_max:
                new_grid_z[x:x + large_grid, y:_y_max] = mean_snir
            elif x + large_grid >= _x_max and y + large_grid < _y_max:
                new_grid_z[x:_x_max, y:y + large_grid] = mean_snir
            else:
                new_grid_z[x:_x_max, y:_y_max] = mean_snir

    return new_grid_z


def plot_snir_binary(ax, x_max, y_max, resolution, grid_z, snir_min):
    """绘制 SNIR 的二值图
    """
    # 计算 x 和 y 坐标
    x_max, y_max = x_max // resolution, y_max // resolution
    threshold = snir_min
    cmap = ListedColormap(['black', 'green'])
    bounds = [-5, threshold, 50]
    norm = BoundaryNorm(bounds, cmap.N)

    # 使用 imshow 显示数据，并设置自定义颜色映射和归一化
    cax = ax.imshow(grid_z.T, extent=(0, x_max * resolution, 0, y_max * resolution), origin='lower', cmap=cmap,
                    norm=norm)

    # 添加颜色条
    cbar = plt.colorbar(cax, ax=ax, ticks=[-5, threshold, 50])
    cbar.ax.set_yticklabels(['-inf', str(threshold), 'inf'])


def plot_snir_map(ax, x_min, y_min, x_max, y_max, threshold, grid_z, alpha=0.7):
    """绘制 SNIR 的底图
    """
    # 设置 NaN 的颜色为黑色
    grid_z_masked = np.where(grid_z <= threshold, np.nan, grid_z)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color='black')

    # grid_z_masked = grid_z.copy()
    # cmap = plt.cm.viridis

    # 绘制 grid_z 数值
    cax = ax.imshow(grid_z_masked, extent=(x_min, x_max, y_min, y_max), origin='lower',cmap=cmap) # 能和sinr原始底图对应
    # 黑色区域（NaN）保持不透明，其余区域按 alpha 透明
    alpha_map = np.where(np.isnan(grid_z_masked), 0.7, alpha)
    cax.set_alpha(alpha_map)

    # 添加颜色条
    plt.colorbar(cax, ax=ax)


# def plot_trajectories(ax, trajectories):
#     """绘制车辆轨迹信息
#     """
#     # first = 0
#     for vehicle, path in trajectories.items():
#         # 提取 x 和 y 坐标
#         x_coords, y_coords = zip(*path)
#         # x_coords = -x_coords
#         # y_coords = [3260-i for i in y_coords]
#         # y_coords = tuple(y_coords)
#
#         # 绘制轨迹的第一个点
#         ax.scatter(x_coords[0], y_coords[0], s=100, c='#1e90ff', marker='*')
#
#         # 点的附近加一个标签
#         ax.annotate("UAM start", xy=(x_coords[0], y_coords[0]), xytext=(x_coords[0] + 50, y_coords[0] + 50))
#
#         # 绘制轨迹
#         ax.plot(x_coords, y_coords, c='#e34a33', label="MSHA-RL")
#
#         # 绘制轨迹的最后一个点
#         if path:
#             ax.scatter(x_coords[-1], y_coords[-1], s=200, c='#e34a33', marker='*')
#             # 点旁边加一个标签
#             ax.annotate("UAM current", xy=(x_coords[-1], y_coords[-1]), xytext=(x_coords[-1] - 100, y_coords[-1] - 500))
#
#     # 添加图例
#     ax.legend()
def plot_trajectories(ax, trajectories, end_points=None):
    """绘制多架无人机轨迹
    trajectories: dict
        key   -> drone_id (e.g. 'drone_1')
        value -> [(x, y), (x, y), ...]
    """

    colors = ['#e34a33', '#3182bd', '#31a354', '#756bb1']  # 可扩展
    markersize_start = 60

    def _format_uam_name(drone_id):
        if isinstance(drone_id, str) and drone_id.startswith("drone_"):
            suffix = drone_id.split("drone_")[-1]
            if suffix.isdigit():
                return f"UAM{suffix}"
        return str(drone_id)

    def _extract_uam_index(drone_id):
        if isinstance(drone_id, str) and drone_id.startswith("drone_"):
            suffix = drone_id.split("drone_")[-1]
            if suffix.isdigit():
                return int(suffix)
        return None

    for idx, (drone_id, path) in enumerate(trajectories.items()):
        if not path:
            continue

        # 拆分 x / y
        x_coords, y_coords = zip(*path)

        color = colors[idx % len(colors)]
        uam_name = _format_uam_name(drone_id)
        uam_idx = _extract_uam_index(drone_id)

        # 起点
        ax.scatter(
            x_coords[0], y_coords[0],
            s=markersize_start,
            c=color,
            marker='*',
            zorder=5
        )
        # 轨迹线
        uam_label = f"UAM {uam_idx}" if uam_idx is not None else drone_id
        ax.plot(
            x_coords,
            y_coords,
            c=color,
            linewidth=2,
            label=uam_label
        )

        # 终点 / 当前点（不绘制marker，仅标注文本）
        current_x, current_y = x_coords[-1], y_coords[-1]
        best_offset = (-80, -80)

        # 按该 trajectory 最后落点匹配最近终点D
        target_d_label = None
        if end_points:
            nearest_d_point = min(
                end_points,
                key=lambda d_pos: np.hypot(current_x - d_pos[0], current_y - d_pos[1])
            )
            target_d_label = (nearest_d_point[0] + 40, nearest_d_point[1] + 40)

        # 直接把 Ux current 放到 Dx 文本右下方（固定偏移，不做重叠判断）
        if target_d_label is not None:
            dx_right_down = 160
            dy_right_down = -250
            best_offset = (
                (target_d_label[0] + dx_right_down) - current_x,
                (target_d_label[1] + dy_right_down) - current_y,
            )

        ax.annotate(
            f"{uam_name} current",
            xy=(x_coords[-1], y_coords[-1]),
            xytext=(x_coords[-1] + best_offset[0], y_coords[-1] + best_offset[1]),
            fontsize=8
        )

    ax.legend()


def plot_goal_points(ax, goal_points, color, marker, point_type):
    """绘制目标点
    """
    # if point_type == "S":
    #     label = "Passenger Start"
    # else:
    #     label = "Passenger Destination"

    for idx, point in enumerate(goal_points):
        ax.scatter(*point, s=10, c=color, marker=marker, label=f"{point_type}$_{idx+1}$")
        ax.annotate(f"{point_type}$_{idx+1}$", xy=point, xytext=(point[0] + int(40), point[1] + int(40)),fontsize=8)

    # 添加图例
    # ax.legend()
