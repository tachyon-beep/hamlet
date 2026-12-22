"""
Video renderer for episode replay.

Renders episode frames to numpy arrays for video encoding.
Uses matplotlib for high-quality visualization suitable for YouTube.
"""

import logging

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import is_color_like, to_rgba
from matplotlib.figure import Figure
from PIL import ImageColor

from townlet.config.presentation_config import PresentationConfig

logger = logging.getLogger(__name__)

#: Every affordance whose pack declares no colour is drawn in this one colour, whatever it is called.
NEUTRAL_AFFORDANCE_COLOR = "#95a5a6"

type Rgba = tuple[float, float, float, float]


def drawable_colour(subject: str, declared: str | None, *, neutral: str) -> Rgba:
    """The declared CSS colour as RGBA, or the neutral colour when none is declared.

    Browsers accept more colour functions than matplotlib and Pillow can parse. Such a colour is
    drawn neutral with a warning that names it, never replaced by a guess.
    """
    if declared is None:
        return to_rgba(neutral)
    if declared.lower() == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    if is_color_like(declared.lower()):
        return to_rgba(declared.lower())
    try:
        red, green, blue = ImageColor.getrgb(declared)[:3]
    except ValueError:
        logger.warning("Video export cannot draw the colour %r declared for %s. It is drawn in the neutral colour.", declared, subject)
        return to_rgba(neutral)
    return (red / 255, green / 255, blue / 255, 1.0)


class EpisodeVideoRenderer:
    """Renders episode frames for video export.

    Produces high-quality matplotlib visualizations optimized for YouTube.
    """

    def __init__(self, *, width: int, height: int, presentation: PresentationConfig | None, dpi: int = 100, style: str = "dark"):
        """Initialize video renderer.

        Args:
            width: Arena cells along x (the recording's substrate)
            height: Arena cells along y
            presentation: The pack's declared presentation, or None to draw everything in the neutral style
            dpi: Dots per inch (100 = 1600×900, 150 = 2400×1350)
            style: Visual style ("dark" or "light")
        """
        self.width = width
        self.height = height
        self.dpi = dpi
        self.style = style

        # Set style
        if style == "dark":
            plt.style.use("dark_background")
            self.bg_color = "#1a1a2e"
            self.grid_color = "#16213e"
            self.text_color = "#eee"
            self.agent_color = "#00d9ff"
        else:
            self.bg_color = "#ffffff"
            self.grid_color = "#f0f0f0"
            self.text_color = "#333"
            self.agent_color = "#0066cc"

        self.meter_labels: dict[str, str] = {}
        self.meter_colors: dict[str, Rgba] = {}
        self.affordance_labels: dict[str, str] = {}
        self.affordance_colors: dict[str, Rgba] = {}
        if presentation is not None:
            for name, meter in presentation.meters.items():
                self.meter_labels[name] = meter.label
                self.meter_colors[name] = drawable_colour(name, meter.color, neutral=self.agent_color)
            for name, affordance in presentation.affordances.items():
                self.affordance_labels[name] = affordance.label
                self.affordance_colors[name] = drawable_colour(name, affordance.color, neutral=NEUTRAL_AFFORDANCE_COLOR)

    def render_frame(
        self,
        step_data: dict,
        metadata: dict,
        affordances: dict,
    ) -> np.ndarray:
        """Render single frame to numpy array.

        Args:
            step_data: Step data dict from recording
            metadata: Episode metadata dict
            affordances: Affordance layout dict {name: [x, y]}

        Returns:
            RGB numpy array (H, W, 3) uint8
        """
        # Create figure (16:9 aspect ratio for YouTube)
        fig = Figure(figsize=(16, 9), dpi=self.dpi)
        fig.patch.set_facecolor(self.bg_color)
        canvas = FigureCanvasAgg(fig)

        # Create grid layout
        gs = fig.add_gridspec(2, 3, width_ratios=[2, 1, 1], height_ratios=[3, 1])

        # Main grid view (left, spans both rows)
        ax_grid = fig.add_subplot(gs[:, 0])
        self._render_grid(ax_grid, step_data, affordances, metadata["substrate"]["blocked"])

        # Meters (top right)
        ax_meters = fig.add_subplot(gs[0, 1])
        self._render_meters(ax_meters, step_data, metadata["state_names"], metadata["state_bounds"])

        # Info panel (top right, second column)
        ax_info = fig.add_subplot(gs[0, 2])
        self._render_info(ax_info, step_data, metadata)

        # Q-values (bottom right, spans two columns)
        ax_qvalues = fig.add_subplot(gs[1, 1:])
        self._render_qvalues(ax_qvalues, step_data)

        # Tight layout
        fig.tight_layout()

        # Render to numpy array
        canvas.draw()
        buf = canvas.buffer_rgba()
        frame = np.asarray(buf)

        # Convert RGBA to RGB
        frame_rgb = frame[:, :, :3].copy()

        plt.close(fig)

        return frame_rgb

    def _render_grid(self, ax, step_data: dict, affordances: dict, blocked: list[list[int]]):
        """Render grid with agent and affordances."""
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(-0.5, self.height - 0.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()  # Y increases downward

        # Grid background
        for x in range(self.width):
            for y in range(self.height):
                rect = patches.Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    linewidth=1,
                    edgecolor=self.grid_color,
                    facecolor=self.grid_color,
                    alpha=0.3,
                )
                ax.add_patch(rect)

        for x, y in blocked:
            ax.add_patch(patches.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="#505966", edgecolor="#9aa5b1", linewidth=1, hatch="///"))

        for name, pos in affordances.items():
            x, y = pos[0], pos[1]
            label, color = name, to_rgba(NEUTRAL_AFFORDANCE_COLOR)
            if name in self.affordance_labels:
                label, color = self.affordance_labels[name], self.affordance_colors[name]

            rect = patches.Rectangle(
                (x - 0.4, y - 0.4),
                0.8,
                0.8,
                linewidth=2,
                edgecolor=color,
                facecolor=color,
                alpha=0.7,
            )
            ax.add_patch(rect)

            # Affordance label
            ax.text(x, y, label[:3], ha="center", va="center", fontsize=8, color="white", weight="bold")

        # Draw agent
        agent_pos = step_data["position"]
        agent_x, agent_y = agent_pos[0], agent_pos[1]

        circle = patches.Circle(
            (agent_x, agent_y),
            0.35,
            facecolor=self.agent_color,
            linewidth=2,
            edgecolor="white",
            zorder=10,
        )
        ax.add_patch(circle)

        # Agent label
        ax.text(agent_x, agent_y, "A", ha="center", va="center", fontsize=12, color="white", weight="bold", zorder=11)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Grid View", color=self.text_color, fontsize=14, weight="bold")

    def _render_meters(self, ax, step_data: dict, state_names: list[str], state_bounds: list):
        """Render the agent state roster in its recorded lane order.

        A bounded lane draws a bar spanning its declared [low, high]: the bar's length is the value's
        place in that range, whatever the range. An unbounded lane has no range to draw against, so it
        shows its value as text only.
        """
        values = step_data["state"]
        if not state_names:
            ax.axis("off")  # A world may store no agent scalar. An empty chart would suggest one.
            return
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(state_names) - 0.5)
        ax.set_yticks(
            range(len(state_names)), labels=[self.meter_labels[name] if name in self.meter_labels else name for name in state_names]
        )
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["low", "", "high"])

        for i, value in enumerate(values):
            bounds = state_bounds[i]
            if bounds is None:
                ax.text(0.02, i, f"{value:.3g}", va="center", fontsize=9, color=self.text_color)
                continue
            low, high = bounds
            fraction = min(max((value - low) / (high - low), 0.0), 1.0)
            ax.barh(i, 1.0, height=0.8, left=0, color=self.grid_color, alpha=0.5)
            name = state_names[i]
            color = to_rgba(self.agent_color)
            if name in self.meter_colors:
                color = self.meter_colors[name]
            ax.barh(i, fraction, height=0.8, left=0, color=color, alpha=0.9)
            ax.text(fraction + 0.02, i, f"{value:.3g}", va="center", fontsize=9, color=self.text_color)

        ax.invert_yaxis()
        ax.set_title("Agent Meters", color=self.text_color, fontsize=12, weight="bold")
        ax.tick_params(colors=self.text_color)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(self.text_color)
        ax.spines["left"].set_color(self.text_color)

    def _render_info(self, ax, step_data: dict, metadata: dict):
        """Render the recorded facts of this decision and, apart from them, the whole episode's."""
        ax.axis("off")
        interaction = step_data["interaction"]

        info_lines = [
            f"Episode: {metadata['episode_id']}",
            f"Stage: {metadata['curriculum_stage']}",
            "",
            f"Decision tick: {step_data['step']}",
            f"Action: index {step_data['action']}",
            f"Delivered this tick: {step_data['reward']:.2f}",
        ]
        if interaction["resolved"] is not None:
            result = "in progress"
            if interaction["completed"]:
                result = "completed"
            info_lines.append(f"Target: {interaction['resolved']}, tick {interaction['elapsed_ticks']}, {result}")
        if interaction["interrupted"] is not None:
            info_lines.append(f"Interrupted: {interaction['interrupted']}")

        # Add temporal mechanics if present
        if step_data.get("time_of_day") is not None:
            info_lines.append("")
            info_lines.append(f"Clock phase: {step_data['time_of_day']}")

        if step_data.get("interaction_progress") is not None:
            progress = step_data["interaction_progress"]
            info_lines.append(f"Interaction progress: {progress * 100:.0f}%")

        info_lines += [
            "",
            f"Whole episode: {metadata['live_transitions']} ticks",
            f"Whole episode delivered: {metadata['total_reward']:.1f}",
        ]

        # Render text
        y_pos = 0.95
        for line in info_lines:
            ax.text(
                0.1,
                y_pos,
                line,
                transform=ax.transAxes,
                fontsize=10,
                color=self.text_color,
                verticalalignment="top",
                weight="bold" if line.startswith(("Episode", "Stage", "Decision")) else "normal",
            )
            y_pos -= 0.08

        ax.set_title("Episode Info", color=self.text_color, fontsize=12, weight="bold", loc="left")

    def _render_qvalues(self, ax, step_data: dict):
        """Render the entry scores, the legal choices and the chosen action. A score is not a probability."""
        q_values = step_data.get("q_values")

        if q_values is None or len(q_values) == 0:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Q-values not recorded",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color=self.text_color,
                alpha=0.5,
            )
            return

        # The recording stores action indices, without an action label table.
        action_indices = [str(index) for index in range(len(q_values))]
        action = step_data["action"]
        colors = ["#95a5a6"] * len(q_values)
        if 0 <= action < len(q_values):
            colors[action] = "#2ecc71"

        bars = ax.bar(action_indices, q_values, color=colors, alpha=0.8, edgecolor="white", linewidth=1.5)
        for rect, legal in zip(bars, step_data["action_masks"], strict=True):
            if not legal:
                rect.set(hatch="///", alpha=0.3)

        # Value labels on bars
        for rect, val in zip(bars, q_values):
            height = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                height,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=self.text_color,
                weight="bold",
            )

        ax.set_ylabel("Q-value", color=self.text_color, fontsize=10)
        ax.set_title("Q-values at the decision (green = chosen, hatched = not legal)", color=self.text_color, fontsize=12, weight="bold")
        ax.tick_params(colors=self.text_color)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(self.text_color)
        ax.spines["left"].set_color(self.text_color)
        ax.grid(axis="y", alpha=0.3, color=self.text_color)
