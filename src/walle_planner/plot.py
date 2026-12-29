""" Picture of a mission plan: obstacles, grown obstacles, items, the route. Needs matplotlib (dev dependency only). """
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw to a file, no window (works over SSH and on the TX2)
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

from walle_planner.config import Config
from walle_planner.grid import build_grid
from walle_planner.planner import MissionPlan
from walle_planner.waypoints import Drive, FinalApproach
from walle_planner.world import CircleObstacle, World


def plot_mission(cfg: Config, world: World, plan: MissionPlan, path: Path) -> None :
    grid = build_grid(cfg, world)
    fig, ax = plt.subplots(figsize = (8, 8))

    # Grey: where the robot centre may not be (grown obstacles, map edge, item disks).
    ax.imshow(~grid.free, origin = "lower", extent = (0, grid.width_m, 0, grid.height_m),
              cmap = "Greys", vmin = 0, vmax = 2.5, interpolation = "nearest")

    for obstacle in world.obstacles :
        if isinstance(obstacle, CircleObstacle) :
            ax.add_patch(Circle((obstacle.x_m, obstacle.y_m), obstacle.radius_m, color = "black"))
        else :
            ax.add_patch(Polygon(obstacle.points_m, closed = True, color = "black"))

    planned = set(plan.tour.item_ids)
    for item in world.items :
        colour = "tab:green" if item.id in planned else "tab:red"
        ax.plot(item.x_m, item.y_m, "o", color = colour, markersize = 5)
    for k, item_id in enumerate(plan.tour.item_ids, start = 1) :
        item = next(i for i in world.items if i.id == item_id)
        ax.annotate(str(k), (item.x_m, item.y_m), textcoords = "offset points", xytext = (4, 4), fontsize = 8)

    for step in plan.route.steps :
        if isinstance(step, Drive) and len(step.points) > 1 :
            xs, ys = zip(*step.points)
            ax.plot(xs, ys, "-", color = "tab:blue", linewidth = 1.2)
        elif isinstance(step, FinalApproach) :
            ax.plot([step.start[0], step.pose.x_m], [step.start[1], step.pose.y_m], "-", color = "tab:orange", linewidth = 2)

    ax.plot(world.home.x_m, world.home.y_m, "s", color = "tab:purple", markersize = 8, label = "home")
    ax.plot([], [], "-", color = "tab:blue", label = "drive")
    ax.plot([], [], "-", color = "tab:orange", label = "final approach")
    ax.plot([], [], "o", color = "tab:green", label = "planned item (number = order)")
    if plan.skipped :
        ax.plot([], [], "o", color = "tab:red", label = "skipped item")
    ax.set_xlim(0, grid.width_m)
    ax.set_ylim(0, grid.height_m)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, east)")
    ax.set_ylabel("y (m, north)")
    ax.set_title(
        f"{len(plan.tour.item_ids)} items, {plan.tour.method.replace('_', ' ')}, load {'on' if plan.tour.load_aware else 'off'}: "
        f"{plan.route.total_distance_m:.1f} m driven, planned in {plan.timings_s['total']:.2f} s"
    )
    ax.legend(loc = "upper right", fontsize = 8)
    fig.tight_layout()
    fig.savefig(path, dpi = 150)
    plt.close(fig)


def plot_simulation(cfg: Config, world: World, report, hidden, path: Path) -> None :
    """ A simulated mission: where the robot really went (solid) and where it thought it was (dashed). """
    grid = build_grid(cfg, world)
    fig, ax = plt.subplots(figsize = (8, 8))
    ax.imshow(~grid.free, origin = "lower", extent = (0, grid.width_m, 0, grid.height_m),
              cmap = "Greys", vmin = 0, vmax = 2.5, interpolation = "nearest")
    for obstacle in world.obstacles :
        if isinstance(obstacle, CircleObstacle) :
            ax.add_patch(Circle((obstacle.x_m, obstacle.y_m), obstacle.radius_m, color = "black"))
        else :
            ax.add_patch(Polygon(obstacle.points_m, closed = True, color = "black"))
    for obstacle in hidden :
        ax.add_patch(Circle((obstacle.x_m, obstacle.y_m), obstacle.radius_m, color = "tab:red", alpha = 0.8))

    picked = set(report.result.picked)
    for item in world.items :
        ax.plot(item.x_m, item.y_m, "o", color = "tab:green" if item.id in picked else "tab:red", markersize = 5)

    trace = report.rover.trace + [(report.rover.time_s, report.rover.true_pose, report.rover.estimated_pose)]
    ax.plot([t[1][0] for t in trace], [t[1][1] for t in trace], "-", color = "tab:blue", linewidth = 1.2, label = "true path")
    ax.plot([t[2][0] for t in trace], [t[2][1] for t in trace], "--", color = "tab:orange", linewidth = 1.0,
            label = "estimated path (flow + IMU)")
    ax.plot(world.home.x_m, world.home.y_m, "s", color = "tab:purple", markersize = 8, label = "home")
    ax.plot([], [], "o", color = "tab:green", label = "picked")
    if report.result.skipped :
        ax.plot([], [], "o", color = "tab:red", label = "skipped")
    if hidden :
        ax.plot([], [], "o", color = "tab:red", alpha = 0.8, label = "hidden obstacle")
    ax.set_xlim(0, grid.width_m)
    ax.set_ylim(0, grid.height_m)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, east)")
    ax.set_ylabel("y (m, north)")
    r = report.result
    ok = sum(s.in_arm_window for s in report.stops)
    ax.set_title(f"simulated: {len(r.picked)}/{len(report.plan.tour.item_ids)} picked, {r.detours} detours, "
                 f"{ok}/{len(report.stops)} stops in arm window, {report.rover.time_s / 60:.1f} min")
    ax.legend(loc = "upper right", fontsize = 8)
    fig.tight_layout()
    fig.savefig(path, dpi = 150)
    plt.close(fig)
