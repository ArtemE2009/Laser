import matplotlib
matplotlib.use('QtAgg')

from PySide6.QtWidgets import (
    QDialog, QFormLayout, QLineEdit, QDoubleSpinBox, QDialogButtonBox,
    QVBoxLayout, QLabel, QSpinBox
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from database import LaserModel


class ModelDialog(QDialog):
    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.setWindowTitle('Модель лазера')
        self.setMinimumWidth(560)
        self.__result = None

        self.__name_edit = QLineEdit()
        self.__comment_edit = QLineEdit()

        self.__gamma_p_spin = QDoubleSpinBox()
        self.__gamma_p_spin.setRange(0.0, 100.0)
        self.__gamma_p_spin.setDecimals(4)
        self.__gamma_p_spin.setSingleStep(0.01)
        self.__gamma_p_spin.setSuffix(' с⁻¹')
        self.__gamma_p_spin.setValue(4.0)

        self.__gamma_e_spin = QDoubleSpinBox()
        self.__gamma_e_spin.setRange(0.0, 1.0)
        self.__gamma_e_spin.setDecimals(4)
        self.__gamma_e_spin.setSingleStep(0.001)
        self.__gamma_e_spin.setSuffix(' с⁻¹')
        self.__gamma_e_spin.setValue(0.03)

        self.__mu_spin = QDoubleSpinBox()
        self.__mu_spin.setRange(0.0, 10.0)
        self.__mu_spin.setDecimals(4)
        self.__mu_spin.setSingleStep(0.01)
        self.__mu_spin.setValue(1.2)

        self.__r_fb_spin = QDoubleSpinBox()
        self.__r_fb_spin.setRange(0.0, 1.0)
        self.__r_fb_spin.setDecimals(4)
        self.__r_fb_spin.setSingleStep(0.001)
        self.__r_fb_spin.setValue(0.03)

        self.__psi_fb_spin = QDoubleSpinBox()
        self.__psi_fb_spin.setRange(0.0, 6.2832)
        self.__psi_fb_spin.setDecimals(4)
        self.__psi_fb_spin.setSingleStep(0.01)
        self.__psi_fb_spin.setSuffix(' рад')
        self.__psi_fb_spin.setValue(0.2 * 3.14159)

        self.__P0_spin = QDoubleSpinBox()
        self.__P0_spin.setRange(0.0, 1.0)
        self.__P0_spin.setDecimals(6)
        self.__P0_spin.setSingleStep(1e-5)
        self.__P0_spin.setValue(1e-4)

        self.__N0_spin = QDoubleSpinBox()
        self.__N0_spin.setRange(0.0, 10.0)
        self.__N0_spin.setDecimals(4)
        self.__N0_spin.setSingleStep(0.01)
        self.__N0_spin.setValue(1.1)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow('Название:', self.__name_edit)
        form.addRow('Комментарий:', self.__comment_edit)
        form.addRow('Скорость затухания фотонов (gamma_p):', self.__gamma_p_spin)
        form.addRow('Скорость рекомбинации носителей (gamma_e):', self.__gamma_e_spin)
        form.addRow('Параметр накачки (mu):', self.__mu_spin)
        form.addRow('Коэффициент обратной связи зеркала (r_fb):', self.__r_fb_spin)
        form.addRow('Фаза обратной связи (psi_fb):', self.__psi_fb_spin)
        form.addRow('Начальная оптическая мощность (P0):', self.__P0_spin)
        form.addRow('Начальная плотность носителей (N0):', self.__N0_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

        if model is not None:
            self.__name_edit.setText(model.name)
            self.__comment_edit.setText(model.comment)
            self.__gamma_p_spin.setValue(model.gamma_p)
            self.__gamma_e_spin.setValue(model.gamma_e)
            self.__mu_spin.setValue(model.mu)
            self.__r_fb_spin.setValue(model.r_fb)
            self.__psi_fb_spin.setValue(model.psi_fb)
            self.__P0_spin.setValue(model.P0)
            self.__N0_spin.setValue(model.N0)

    def accept(self):
        self.__result = LaserModel(
            name=self.__name_edit.text().strip(),
            comment=self.__comment_edit.text().strip(),
            gamma_p=self.__gamma_p_spin.value(),
            gamma_e=self.__gamma_e_spin.value(),
            mu=self.__mu_spin.value(),
            r_fb=self.__r_fb_spin.value(),
            psi_fb=self.__psi_fb_spin.value(),
            P0=self.__P0_spin.value(),
            N0=self.__N0_spin.value(),
        )
        super().accept()

    def model(self):
        return self.__result


class SelectionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Выбор модели')
        self.__id_spin = QSpinBox()
        self.__id_spin.setRange(1, 999999)
        self.__id_spin.setValue(1)

        form = QFormLayout()
        form.addRow('Введите ID модели:', self.__id_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Вы не выбрали модель лазера. Укажите ID модели:'))
        layout.addLayout(form)
        layout.addWidget(buttons)

    def get_id(self):
        return self.__id_spin.value()


class PlotDialog(QDialog):
    def __init__(self, parent=None, title='График'):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(800, 600)
        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_figure(self):
        return self.figure


class ComparisonDialog(QDialog):
    def __init__(self, parent=None, title='Сравнение'):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 700)
        self.figure = Figure(figsize=(9, 6))
        self.canvas = FigureCanvas(self.figure)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_figure(self):
        return self.figure

    def set_errors(self, text):
        self.error_label.setText(text)