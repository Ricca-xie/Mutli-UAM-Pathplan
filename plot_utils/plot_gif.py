'''
@Author: WANG Maonan
@Date: 2024-05-29 17:27:13
@Description: 将轨迹图转化为动图 GIF
@LastEditTime: 2024-05-29 18:45:01
'''
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import imageio.v2 as imageio
from pathlib import Path


def render_trajectory_gif(
        x_min, y_min, x_max, y_max, resolution, grid_z,
        trajectories, goal_points, speed, snir_threshold,
        gif_path, duration=1.5, goal_step_times=None
) -> None:
    """
    将轨迹图转化为动图 GIF，每一个 step 走一步
    
    参数:
        x_min, y_min, x_max, y_max: 地图边界
        resolution: 分辨率
        grid_z: SNIR 网格数据
        trajectories: 轨迹字典，格式为 {drone_id: [(x, y), (x, y), ...]}
        goal_points: 起点和终点列表，格式为 [(start, end), ...]
        speed: 速度
        snir_threshold: SNIR 阈值
        gif_path: GIF 保存路径
        duration: 每帧显示时间（秒），默认 1.5 秒
        goal_step_times: 乘客出现时间步列表，格式为 [step_S1, step_S2, ...]，如果为None则所有乘客在step 0出现
    """
    
    # 如果没有提供goal_step_times，默认所有乘客在step 0出现
    if goal_step_times is None:
        goal_step_times = [0] * len(goal_points)
    
    # 创建临时文件夹存储每一帧
    temp_dir = Path(gif_path).parent / "temp_frames"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取起点和终点
    start_points = []
    end_points = []
    for start, end in goal_points:
        start_points.append(start)
        end_points.append(end)
    
    # 生成新的网格
    new_grid_z = generate_new_grid_z(
        0, 0, x_max, y_max, resolution, grid_z, 
        scale=speed, snir_threshold=snir_threshold
    )
    
    # 找到最长的轨迹长度
    max_steps = max(len(path) for path in trajectories.values()) if trajectories else 1
    
    # 找到最后一个乘客出现的步骤（D出现的步骤设为max_steps）
    max_goal_step = max(goal_step_times) if goal_step_times else 0
    
    # 存储所有帧的路径
    frame_paths = []
    
    # 逐步生成每一帧
    for step in range(max_steps + 1):  # +1 是为了包含最后一帧
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, y_max)
        
        # 绘制 SNIR 底图
        plot_snir_map(ax, 0, 0, x_max, y_max, snir_threshold, new_grid_z)
        
        # 根据时间步动态显示S和D（同一乘客的S和D同时出现）
        for idx, (start_point, end_point, appear_step) in enumerate(zip(start_points, end_points, goal_step_times)):
            if step >= appear_step:  # 当前步骤达到乘客出现时间，S和D同时显示
                # 显示起点 S
                ax.scatter(
                    start_point[0], start_point[1],
                    s=60,
                    c='#1e90ff',
                    marker='>',
                    zorder=5
                )
                ax.annotate(
                    f"S$_{idx+1}$",
                    xy=start_point,
                    xytext=(start_point[0] + 40, start_point[1] + 40),
                    fontsize=8
                )
                
                # 显示终点 D
                ax.scatter(
                    end_point[0], end_point[1],
                    s=60,
                    c='#1e90ff',
                    marker='o',
                    zorder=5
                )
                ax.annotate(
                    f"D$_{idx+1}$",
                    xy=end_point,
                    xytext=(end_point[0] + 40, end_point[1] + 40),
                    fontsize=8
                )
        
        # 绘制到当前步骤的轨迹
        plot_trajectories_step(ax, trajectories, step, max_steps=max_steps, end_points=end_points)
        
        # 添加步骤信息
        ax.text(0.02, 0.98, f'Step: {step}/{max_steps}', 
                transform=ax.transAxes, 
                fontsize=12, 
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 保存当前帧
        frame_path = temp_dir / f"frame_{step:04d}.png"
        plt.savefig(frame_path, dpi=150)
        frame_paths.append(str(frame_path))
        plt.close(fig)
    
    # 使用 imageio 生成 GIF
    print(f"正在生成 GIF 动画...")
    images = []
    for frame_path in frame_paths:
        images.append(imageio.imread(frame_path))
    
    # 创建输出目录
    os.makedirs(Path(gif_path).parent, exist_ok=True)
    
    # duration 单位是秒，imageio 需要毫秒
    imageio.mimsave(gif_path, images, duration=duration*1000, loop=0)
    
    # 清理临时文件
    for frame_path in frame_paths:
        os.remove(frame_path)
    temp_dir.rmdir()
    
    print(f"GIF 已保存到: {gif_path}")



def generate_new_grid_z(x_min, y_min, x_max, y_max, resolution, grid_z, scale=320, snir_threshold=-17):
    """生成新的网格数据"""
    _x_max, _y_max = int((x_max - x_min) // resolution), int((y_max - y_min) // resolution)
    large_grid = int((scale) / resolution)
    new_grid_z = np.zeros((_x_max, _y_max))

    for x in range(0, _x_max, large_grid):
        for y in range(0, _y_max, large_grid):
            snir = []
            for k in range(x, x + large_grid):
                for l in range(y, y + large_grid):
                    if k < _x_max and l < _y_max:
                        snir.append(grid_z[k, l])
            mean_snir = np.nanmean(snir)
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


def plot_snir_map(ax, x_min, y_min, x_max, y_max, threshold, grid_z):
    """绘制 SNIR 的底图"""
    grid_z_masked = np.where(grid_z <= threshold, np.nan, grid_z)
    cmap = plt.cm.viridis
    cmap.set_bad(color='black')

    cax = ax.imshow(grid_z_masked, extent=(x_min, x_max, y_min, y_max), origin='lower', cmap=cmap)
    cax.set_alpha(0.7)

    plt.colorbar(cax, ax=ax)


def plot_trajectories_step(ax, trajectories, current_step, max_steps, end_points=None):
    """绘制多架无人机到当前步骤的轨迹"""
    colors = ['#e34a33', '#3182bd', '#31a354', '#756bb1']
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

        # 获取到当前步骤的轨迹
        current_path = path[:min(current_step + 1, len(path))]
        if not current_path:
            continue
        
        x_coords, y_coords = zip(*current_path)
        color = colors[idx % len(colors)]
        uam_name = _format_uam_name(drone_id)
        uam_idx = _extract_uam_index(drone_id)

        # 绘制起点
        ax.scatter(
            x_coords[0], y_coords[0],
            s=markersize_start,
            c=color,
            marker='*',
            zorder=5
        )
        # 绘制轨迹线
        if len(current_path) > 1:
            uam_label = f"UAM {uam_idx}" if uam_idx is not None else drone_id
            ax.plot(
                x_coords,
                y_coords,
                c=color,
                linewidth=2,
                label=uam_label,
                zorder=4
            )

        # 仅在最后一帧显示当前位置文本（不绘制marker）
        if len(current_path) > 0 and current_step >= max_steps:
            current_x, current_y = x_coords[-1], y_coords[-1]
            best_offset = (-80, -80)

            target_d_label = None
            if end_points:
                nearest_d_point = min(
                    end_points,
                    key=lambda d_pos: np.hypot(current_x - d_pos[0], current_y - d_pos[1])
                )
                target_d_label = (nearest_d_point[0] + 40, nearest_d_point[1] + 40)

            if target_d_label is not None:
                dx_right_down = 160
                dy_right_down = -300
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
    """绘制目标点"""
    for idx, point in enumerate(goal_points):
        # ax.scatter(*point, s=10, c=color, marker=marker, label=f"{point_type}$_{idx+1}$")
        ax.scatter(*point, s=10, c=color, marker=marker)
        ax.annotate(
            f"{point_type}$_{idx+1}$", 
            xy=point, 
            xytext=(point[0] + int(40), point[1] + int(40)),
            fontsize=8
        )

