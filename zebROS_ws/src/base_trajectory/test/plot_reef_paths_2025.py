#!/usr/bin/env python3
"""Draw the results of reef_paths_2025.py.

    plot_reef_paths_2025.py reef_paths_2025.json
writes 2 images next to the json file
    _field.png  every path on the field, colored by speed
    _paths.png  each path by itself, with the robot drawn every 0.2 seconds
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402

from reef_paths_2025 import FIELD_LENGTH, FIELD_WIDTH, REEF_CENTER, REEF_INRADIUS, REEF_TAGS, STATION_TAGS, footprint, unit  # noqa: E402

INK, MUTED, WALL, CARPET, REEF, KEEP_OUT = '#191919', '#666666', '#8c8c8c', '#f6f6f4', '#d9d9d6', '#ececea'
PATH, FACING, BAD = '#257de0', '#f47230', '#dc3c3d'
SPEED = LinearSegmentedColormap.from_list('speed', ['#b6d5f8', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e'])


def reef_outline(alliance, clearance=0.0):
    """Everything within clearance of the reef. The points of the reef turn into arcs."""
    corners = np.array(REEF_CENTER[alliance]) + [REEF_INRADIUS / np.cos(np.pi / 6) * unit(np.radians(30 + 60 * i)) for i in range(6)]
    if clearance == 0:
        return corners
    return np.concatenate([corner + [clearance * unit(np.radians(60 * i + a)) for a in range(0, 61, 5)] for i, corner in enumerate(corners)])


def draw_field(ax, alliances, clearance, labels=True):
    """The parts of the field which matter here: walls, coral stations and the reefs."""
    # The line across each corner is the coral station
    def corner_cut(tag):
        x, y, yaw = tag
        slope = -np.cos(np.radians(yaw)) / np.sin(np.radians(yaw))
        wall_x, wall_y = (0 if x < FIELD_LENGTH / 2 else FIELD_LENGTH), (0 if y < FIELD_WIDTH / 2 else FIELD_WIDTH)
        return (wall_x, y + slope * (wall_x - x)), (x + (wall_y - y) / slope, wall_y)
    b12, b13 = (corner_cut(STATION_TAGS['blue'][i]) for i in (12, 13))
    r1, r2 = (corner_cut(STATION_TAGS['red'][i]) for i in (1, 2))
    ax.add_patch(Polygon([b12[0], b12[1], r1[1], r1[0], r2[0], r2[1], b13[1], b13[0]], fc=CARPET, ec=WALL, lw=1.5, zorder=0))
    ax.add_patch(Rectangle((FIELD_LENGTH / 2 - 0.05, 0), 0.1, FIELD_WIDTH, fc=REEF, zorder=1))
    for alliance in alliances:
        if clearance:
            ax.add_patch(Polygon(reef_outline(alliance, clearance), fc=KEEP_OUT, ec=WALL, lw=0.8, ls=(0, (4, 3)), zorder=0.5))
        ax.add_patch(Polygon(reef_outline(alliance), fc=REEF, ec=MUTED, lw=1, zorder=1))
        for station, cut in zip(STATION_TAGS[alliance], (b12, b13) if alliance == 'blue' else (r1, r2)):
            ax.plot(*np.array(cut).T, color=INK, lw=3, solid_capstyle='butt', zorder=2)
            if labels:
                x, y, yaw = STATION_TAGS[alliance][station]
                ax.text(*(np.array((x, y)) - 0.42 * unit(np.radians(yaw))), station, ha='center', va='center', fontsize=9, color=INK)
        if labels:
            for face, (x, y, yaw) in REEF_TAGS[alliance].items():
                ax.text(*(np.array((x, y)) - 0.25 * unit(np.radians(yaw))), face, ha='center', va='center', fontsize=8, color=INK, zorder=2)
    ax.set_aspect('equal')
    ax.axis('off')


def robot_shapes(path, times):
    """Outline of the robot at each time, and a mark along its front."""
    t, yaw = path['t'], np.unwrap(path['yaw'])
    bodies = [footprint(*(np.interp(time, t, v) for v in (path['x'], path['y'], yaw))) for time in times]
    return bodies, [(corners[0], corners[3]) for corners in bodies]


def plot_field(results, filename):
    alliances = sorted({r['alliance'] for r in results})
    fig, ax = plt.subplots(figsize=(15, 7.6) if len(alliances) > 1 else (9, 8))
    draw_field(ax, alliances, results[0]['clearance'])
    lines = None
    for r in results:
        if 'path' not in r:
            continue
        path = r['path']
        points = np.stack([path['x'], path['y']], axis=1)
        speed = np.hypot(path['vx'], path['vy'])
        lines = ax.add_collection(LineCollection(np.stack([points[:-1], points[1:]], axis=1), array=(speed[1:] + speed[:-1]) / 2, cmap=SPEED,
                                                 norm=plt.Normalize(0, r['params']['max_vel']), linewidths=2.4, capstyle='round', zorder=3))
        bodies, fronts = robot_shapes(path, (path['t'][0], path['t'][-1]))
        ax.add_collection(PolyCollection(bodies, facecolors='none', edgecolors=MUTED, linewidths=0.8, zorder=2.5))
        ax.add_collection(LineCollection(fronts, colors=FACING, linewidths=2, zorder=2.6))
    ax.set_xlim(-0.1, FIELD_LENGTH + 0.1 if len(alliances) > 1 else FIELD_LENGTH / 2 + 0.2)
    if alliances == ['red']:
        ax.set_xlim(FIELD_LENGTH / 2 - 0.2, FIELD_LENGTH + 0.1)
    ax.set_ylim(-0.1, FIELD_WIDTH + 0.1)
    good = sum(not r['problems'] for r in results)
    ax.set_title(f'2025 coral station to reef: {good} of {len(results)} paths pass every check', loc='left', fontsize=15, color=INK, pad=32)
    if lines:
        bar = fig.colorbar(lines, ax=ax, orientation='horizontal', fraction=0.035, pad=0.02, aspect=50)
        bar.set_label('Speed (m/s)', color=MUTED)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0)
    ax.legend(handles=[Line2D([], [], color=FACING, lw=2, label='Front of the robot'),
                       Patch(fc=KEEP_OUT, ec=WALL, ls='--', label=f"Bumpers stay out until in front of the target face ({results[0]['clearance']:g} m)")],
              loc='lower left', bbox_to_anchor=(-0.01, 1), ncol=2, frameon=False, fontsize=10, labelcolor=MUTED)
    fig.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_paths(results, filename):
    groups = sorted({(r['alliance'], r['station']) for r in results})
    faces = {alliance: sorted(REEF_TAGS[alliance]) for alliance in REEF_TAGS}
    fig, axes = plt.subplots(len(groups), 6, figsize=(21, 3.9 * len(groups) + 0.8), squeeze=False)
    for r in results:
        ax = axes[groups.index((r['alliance'], r['station']))][faces[r['alliance']].index(r['face'])]
        draw_field(ax, [r['alliance']], r['clearance'], labels=False)
        ax.set_xlim(*((-0.1, FIELD_LENGTH / 2 + 0.1) if r['alliance'] == 'blue' else (FIELD_LENGTH / 2 - 0.1, FIELD_LENGTH + 0.1)))
        ax.set_ylim(-0.1, FIELD_WIDTH + 0.1)
        ax.set_title(f"Station {r['station']} to face {r['face']}", loc='left', fontsize=12, color=INK, pad=18)
        if 'path' not in r:
            ax.text(0, 1.02, 'planning failed', transform=ax.transAxes, color=BAD, fontsize=9.5)
            continue
        path, m = r['path'], r['metrics']
        bodies, fronts = robot_shapes(path, np.append(np.arange(0, path['t'][-1] - 0.1, 0.2), path['t'][-1]))
        ax.add_collection(PolyCollection(bodies, facecolors=(1, 1, 1, 0.45), edgecolors=MUTED, linewidths=0.6, zorder=2.5))
        ax.add_collection(LineCollection(fronts, colors=INK, linewidths=1.6, zorder=2.6))
        x, y, t = (np.array(path[k]) for k in ('x', 'y', 't'))
        ax.plot(x, y, color=PATH, lw=2.2, zorder=3, solid_capstyle='round')
        facing = t >= t[-1] - m['facing_time']
        ax.plot(x[facing], y[facing], color=FACING, lw=3.2, zorder=3.1, solid_capstyle='round')
        for wx, wy, _ in r['waypoints']:
            ax.plot(wx, wy, 'o', ms=4.5, mfc='white', mec=INK, mew=1, zorder=4)
        text = f"{m['time']:.2f} s, {m['reef_clearance']:.2f} m clear, sees tag for {m['facing_time']:.2f} s"
        if r['problems']:
            text = f"{m['time']:.2f} s: " + ', '.join(r['problems'])
        ax.text(0, 1.02, text, transform=ax.transAxes, color=BAD if r['problems'] else MUTED, fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=PATH, lw=2.2, label='Path'), Line2D([], [], color=FACING, lw=3.2, label='Facing the tag on the target face, until the end'),
                        Line2D([], [], color=INK, lw=1.6, label='Front of the robot, every 0.2 s'),
                        Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec=INK, label='Waypoint')],
               loc='lower center', ncol=4, frameon=False, fontsize=12, labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0.045 if len(groups) < 3 else 0.025, 1, 1), h_pad=2)
    fig.savefig(filename, dpi=110, facecolor='white')
    plt.close(fig)


def plot_results(results, json_name):
    base = os.path.splitext(json_name)[0]
    for plot, name in ((plot_field, f'{base}_field.png'), (plot_paths, f'{base}_paths.png')):
        plot(results, name)
        print(f'Wrote {name}')


if __name__ == '__main__':
    with open(sys.argv[1]) as results_file:
        plot_results(json.load(results_file), sys.argv[1])
