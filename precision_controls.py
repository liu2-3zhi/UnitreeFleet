"""Shared inputs for direct and choreographed Go2 movement."""

from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QGridLayout, QLabel, QWidget

from backend import PRECISION_MAX_ANGLE_DEG, PRECISION_MAX_DISTANCE_M
from i18n import tr


class PrecisionMoveInputs(QWidget):
    valueChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._degrees_per_unit = 1.0

        self._distance = self._distance_input()
        self._lateral = self._distance_input()

        self._direction = self._direction_selector("转向", "向左", "向右")
        self._longitudinal_direction = self._direction_selector("前后方向", "前进", "后退")
        self._lateral_direction = self._direction_selector("横向方向", "向左", "向右")

        self._angle = QDoubleSpinBox()
        self._angle.setRange(0, PRECISION_MAX_ANGLE_DEG)
        self._angle.setDecimals(1)
        self._angle.setSingleStep(5)
        self._angle.valueChanged.connect(self.valueChanged)

        self._unit = QComboBox()
        self._unit.addItem("°", 1.0)
        self._unit.addItem(tr("圈"), 360.0)
        self._unit.setAccessibleName(tr("旋转单位"))
        self._unit.currentIndexChanged.connect(self._change_unit)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        turn = QLabel(tr("旋转"))
        turn.setBuddy(self._angle)
        layout.addWidget(turn, 0, 0)
        layout.addWidget(self._angle, 0, 1)
        layout.addWidget(self._unit, 0, 2)
        layout.addWidget(self._direction, 0, 3)
        distance = QLabel(tr("前后距离"))
        distance.setBuddy(self._distance)
        layout.addWidget(distance, 1, 0)
        layout.addWidget(self._distance, 1, 1)
        layout.addWidget(self._longitudinal_direction, 1, 3)
        lateral = QLabel(tr("横向距离"))
        lateral.setBuddy(self._lateral)
        layout.addWidget(lateral, 2, 0)
        layout.addWidget(self._lateral, 2, 1)
        layout.addWidget(self._lateral_direction, 2, 3)
        layout.setColumnStretch(4, 1)
        self.setToolTip(tr("先旋转，再按转向后的朝向移动。"))

    def _distance_input(self) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0, PRECISION_MAX_DISTANCE_M)
        spin.setDecimals(2)
        spin.setSingleStep(0.1)
        spin.setSuffix(" m")
        spin.valueChanged.connect(self.valueChanged)
        return spin

    def _direction_selector(self, label: str, positive: str, negative: str) -> QComboBox:
        combo = QComboBox()
        combo.addItem(tr(positive), 1)
        combo.addItem(tr(negative), -1)
        combo.setAccessibleName(tr(label))
        combo.currentIndexChanged.connect(self.valueChanged)
        return combo

    def values(self) -> tuple[float, float, float]:
        distance = self._distance.value() * self._longitudinal_direction.currentData()
        angle = self._angle.value() * self._degrees_per_unit
        lateral = self._lateral.value() * self._lateral_direction.currentData()
        return distance, angle * self._direction.currentData(), lateral

    def set_values(self, distance_m: float, angle_deg: float, lateral_m: float = 0):
        self._distance.setValue(abs(distance_m))
        self._longitudinal_direction.setCurrentIndex(0 if distance_m >= 0 else 1)
        self._lateral.setValue(abs(lateral_m))
        self._lateral_direction.setCurrentIndex(0 if lateral_m >= 0 else 1)
        self._direction.setCurrentIndex(0 if angle_deg >= 0 else 1)
        self._angle.setValue(abs(angle_deg) / self._degrees_per_unit)

    def _change_unit(self):
        degrees = self._angle.value() * self._degrees_per_unit
        scale = self._unit.currentData()
        with QSignalBlocker(self._angle):
            self._degrees_per_unit = scale
            self._angle.setDecimals(1 if scale == 1 else 4)
            self._angle.setMaximum(PRECISION_MAX_ANGLE_DEG / scale)
            self._angle.setSingleStep(5 if scale == 1 else 0.1)
            self._angle.setValue(degrees / scale)
        self.valueChanged.emit()
