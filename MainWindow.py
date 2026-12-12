import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('QtAgg')

import numpy as np
import torch
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtWidgets import (
    QMainWindow, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QMessageBox, QHeaderView, QProgressDialog, QApplication,
)

from database import Database
from MainMenu import MainMenu
from dialogs import ModelDialog, SelectionDialog, PlotDialog, ComparisonDialog
from pinn_model import load_pinn_model, predict_pinn
from training import generate_dataset, train_pinn, solve_powerN
from config import N_SAMPLES, EPOCHS, get_device

if getattr(sys, 'frozen', False):
    APP_DIR = Path(sys.executable).parent
else:
    APP_DIR = Path(__file__).parent

DATASET_FILE = APP_DIR / 'laser_powerN_dataset.h5'
MODEL_FILE = APP_DIR / 'laser_powerN_pinn.pt'

APP_TITLE = (
    'ОПТИМИЗАЦИЯ РЕШЕНИЯ СКОРОСТНЫХ УРАВНЕНИЙ ЛАЗЕРА '
    'С УЧЁТОМ ПАССИВНОЙ ОБРАТНОЙ СВЯЗИ С ПОМОЩЬЮ НЕЙРОННОЙ СЕТИ'
)


class TrainWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(bool, str)

    def __init__(self, device):
        super().__init__()
        self._device = device

    @Slot()
    def run(self):
        try:
            if not DATASET_FILE.exists():
                self.progress.emit(0, 'Генерация датасета…')

                def ds_cb(i, total):
                    pct = int(50 * i / max(total, 1))
                    self.progress.emit(pct, f'Генерация датасета: {i}/{total}')

                generate_dataset(N_SAMPLES, DATASET_FILE, progress_cb=ds_cb)
            else:
                self.progress.emit(50, 'Датасет уже существует, пропуск генерации')

            self.progress.emit(50, 'Обучение PINN…')

            def train_cb(epoch, total, metrics):
                pct = 50 + int(50 * epoch / max(total, 1))
                self.progress.emit(
                    pct,
                    f'Эпоха {epoch}/{total} | '
                    f'train={metrics["train"]:.2e} | '
                    f'val={metrics["val"]:.2e}',
                )

            train_pinn(DATASET_FILE, MODEL_FILE, epochs=EPOCHS,
                       progress_cb=train_cb, device=self._device)
            self.progress.emit(100, 'Готово')
            self.finished.emit(True, 'Обучение завершено')
        except Exception as exc:
            traceback.print_exc()
            self.finished.emit(False, str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)

        screen = QApplication.primaryScreen().availableGeometry()
        w = int(screen.width() * 0.92)
        h = int(screen.height() * 0.92)
        self.resize(w, h)
        self.move(
            screen.center().x() - w // 2,
            screen.center().y() - h // 2,
        )
        self.setMinimumSize(1000, 700)

        self.device = get_device()

        self.db = Database()
        self.pinn_model = None
        self.pinn_scalers = None

        self._train_dialog = None
        self._train_state = None
        self._train_thread = None
        self._train_worker = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.menu = MainMenu(self)
        self.setMenuBar(self.menu)

        self.table = QTableWidget()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet("""
            QTableWidget {
                selection-background-color: #2a82da;
                selection-color: white;
            }
            QTableWidget::item:selected {
                background-color: #2a82da;
                color: white;
            }
            QTableWidget::item:selected:!active {
                background-color: #2a82da;
                color: white;
            }
        """)
        self.table.itemSelectionChanged.connect(self.on_selection_changed)
        layout.addWidget(self.table)

        self.menu.add_requested.connect(self.add_model)
        self.menu.edit_requested.connect(self.edit_model)
        self.menu.delete_requested.connect(self.delete_model)
        self.menu.plot_pn_requested.connect(self.plot_pn)
        self.menu.plot_compare_requested.connect(self.plot_compare)
        self.menu.nn_info_requested.connect(self.show_nn_info)
        self.menu.retrain_requested.connect(self.retrain_pinn)

        self.refresh_table()
        self.menu.set_selection_available(False)

        self.setup_pinn()

    def setup_pinn(self):
        if MODEL_FILE.exists():
            try:
                self.pinn_model, self.pinn_scalers = load_pinn_model(
                    str(MODEL_FILE), self.device)
                print('[setup] Модель загружена из файла, обучение не требуется.')
                return
            except Exception as exc:
                print(f'[setup] Не удалось загрузить модель, запускаю обучение: {exc}')

        self.train_pinn_dialog(force_regenerate=False)

    @Slot()
    def retrain_pinn(self):
        answer = QMessageBox.question(
            self, 'Переобучение',
            'Перегенерировать датасет и переобучить нейросеть?\n'
            'Это может занять несколько минут.',
            QMessageBox.Yes | QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.train_pinn_dialog(force_regenerate=True)

    @Slot(int, str)
    def _on_train_progress(self, percent, message):
        if self._train_dialog is not None:
            self._train_dialog.setValue(percent)
            self._train_dialog.setLabelText(message)

    @Slot(bool, str)
    def _on_train_finished(self, success, message):
        if self._train_state is not None:
            self._train_state['done'] = True
            self._train_state['success'] = success
            self._train_state['message'] = message
        if self._train_dialog is not None:
            self._train_dialog.close()

    def train_pinn_dialog(self, force_regenerate=False):
        if force_regenerate:
            for p in (DATASET_FILE, MODEL_FILE):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        dlg = QProgressDialog('Подготовка нейросетевой модели…', None, 0, 100, self)
        dlg.setWindowTitle('Обучение нейросети')
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setCancelButton(None)

        thread = QThread()
        worker = TrainWorker(self.device)
        worker.moveToThread(thread)

        self._train_dialog = dlg
        self._train_state = {'done': False, 'success': False, 'message': ''}
        self._train_thread = thread
        self._train_worker = worker

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_train_progress)
        worker.finished.connect(self._on_train_finished)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        thread.start()
        dlg.exec()
        thread.wait()

        state = self._train_state
        self._train_dialog = None
        self._train_state = None
        self._train_thread = None
        self._train_worker = None

        if state['done'] and state['success']:
            try:
                self.pinn_model, self.pinn_scalers = load_pinn_model(
                    str(MODEL_FILE), self.device)
                QMessageBox.information(
                    self, 'Готово',
                    f'Нейросетевая модель обучена ({self.device.type.upper()}) и загружена.\n'
                    f'Файл: {MODEL_FILE}')
            except Exception as exc:
                QMessageBox.critical(
                    self, 'Ошибка',
                    f'Не удалось загрузить обученную модель: {exc}')
        elif state['done']:
            QMessageBox.critical(self, 'Ошибка обучения', state['message'])
        else:
            QMessageBox.warning(self, 'Обучение', 'Обучение было прервано.')

    def refresh_table(self):
        models = self.db.all()
        self.table.setRowCount(len(models))
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels([
            'ID', 'Название', 'Комментарий', 'gamma_p', 'gamma_e', 'mu',
            'r_fb', 'psi_fb', 'P0', 'N0',
        ])
        for row, model in enumerate(models):
            self.table.setItem(row, 0, QTableWidgetItem(str(model.id)))
            self.table.setItem(row, 1, QTableWidgetItem(model.name))
            self.table.setItem(row, 2, QTableWidgetItem(model.comment))
            self.table.setItem(row, 3, QTableWidgetItem(f'{model.gamma_p:.4f}'))
            self.table.setItem(row, 4, QTableWidgetItem(f'{model.gamma_e:.4f}'))
            self.table.setItem(row, 5, QTableWidgetItem(f'{model.mu:.4f}'))
            self.table.setItem(row, 6, QTableWidgetItem(f'{model.r_fb:.4f}'))
            self.table.setItem(row, 7, QTableWidgetItem(f'{model.psi_fb:.4f}'))
            self.table.setItem(row, 8, QTableWidgetItem(f'{model.P0:.6f}'))
            self.table.setItem(row, 9, QTableWidgetItem(f'{model.N0:.4f}'))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)

    def get_selected_model(self):
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            return None
        model_id = int(self.table.item(selected[0].row(), 0).text())
        return self.db.get_by_id(model_id)

    def on_selection_changed(self):
        has = len(self.table.selectionModel().selectedRows()) > 0
        self.menu.set_selection_available(has)

    @Slot()
    def add_model(self):
        dialog = ModelDialog(self)
        if dialog.exec() == ModelDialog.Accepted:
            self.db.add(dialog.model())
            self.refresh_table()

    @Slot()
    def edit_model(self):
        model = self.get_selected_model()
        if not model:
            QMessageBox.warning(self, 'Ошибка', 'Модель не выбрана')
            return
        dialog = ModelDialog(self, model)
        if dialog.exec() == ModelDialog.Accepted:
            updated = dialog.model()
            updated.id = model.id
            self.db.update(updated)
            self.refresh_table()

    @Slot()
    def delete_model(self):
        model = self.get_selected_model()
        if not model:
            QMessageBox.warning(self, 'Ошибка', 'Модель не выбрана')
            return
        answer = QMessageBox.question(
            self, 'Удаление',
            f'Удалить модель "{model.name}"?',
            QMessageBox.Yes | QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.db.remove(model)
            self.refresh_table()

    def ask_model_if_none(self):
        model = self.get_selected_model()
        if model is not None:
            return model
        dlg = SelectionDialog(self)
        if dlg.exec() == SelectionDialog.Accepted:
            model_id = dlg.get_id()
            model = self.db.get_by_id(model_id)
            if model is None:
                QMessageBox.warning(self, 'Ошибка',
                                    f'Модель с ID {model_id} не найдена')
                return None
            for row in range(self.table.rowCount()):
                if int(self.table.item(row, 0).text()) == model_id:
                    self.table.selectRow(row)
                    break
            return model
        return None

    @Slot()
    def plot_pn(self):
        model = self.ask_model_if_none()
        if model is None:
            return
        params = {
            'gamma_p': model.gamma_p, 'gamma_e': model.gamma_e,
            'mu': model.mu, 'r_fb': model.r_fb, 'psi_fb': model.psi_fb,
            'P0': model.P0, 'N0': model.N0,
        }
        try:
            t, y = solve_powerN(params)
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Ошибка интегрирования: {exc}')
            return
        P, N = y[:, 0], y[:, 1]

        dlg = PlotDialog(self, f'Графики P(τ) и N(τ) для модели {model.name}')
        fig = dlg.get_figure()
        ax1 = fig.add_subplot(211)
        ax1.plot(t, P)
        ax1.set_ylabel('P = |A|²')
        ax1.grid(alpha=0.3)
        ax2 = fig.add_subplot(212, sharex=ax1)
        ax2.plot(t, N)
        ax2.set_ylabel('N')
        ax2.set_xlabel('τ')
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        dlg.canvas.draw()
        dlg.exec()

    @Slot()
    def plot_compare(self):
        model = self.ask_model_if_none()
        if model is None:
            return
        if self.pinn_model is None:
            QMessageBox.warning(self, 'Ошибка',
                                'Нейросетевая модель не загружена.')
            return
        self.__compare_and_show(model, 'Сравнение PINN и классического метода')

    @Slot()
    def show_nn_info(self):
        if self.pinn_model is None:
            QMessageBox.warning(self, 'Ошибка',
                                'Нейросетевая модель не загружена.')
            return
        params = {
            'gamma_p': 4.0, 'gamma_e': 0.03, 'mu': 1.2,
            'r_fb': 0.03, 'psi_fb': 0.2 * np.pi,
            'P0': 1e-4, 'N0': 1.1,
        }
        self.__compare_and_show_model_params(params, 'Информация о нейросети')

    def __compare_and_show(self, model, title):
        params = {
            'gamma_p': model.gamma_p, 'gamma_e': model.gamma_e,
            'mu': model.mu, 'r_fb': model.r_fb, 'psi_fb': model.psi_fb,
            'P0': 1e-4, 'N0': 1.1,
        }
        self.__compare_and_show_model_params(
            params, f'{title} для модели {model.name}')

    def __compare_and_show_model_params(self, params, title):
        try:
            t, y = solve_powerN(params)
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Ошибка интегрирования: {exc}')
            return
        P_true, N_true = y[:, 0], y[:, 1]

        try:
            P_pred, N_pred = predict_pinn(
                self.pinn_model, self.pinn_scalers, params, t, self.device)
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Ошибка предсказания PINN: {exc}')
            return

        rmse_P = float(np.sqrt(np.mean((P_pred - P_true) ** 2)))
        rmse_N = float(np.sqrt(np.mean((N_pred - N_true) ** 2)))

        dlg = ComparisonDialog(self, title)
        fig = dlg.get_figure()
        ax1 = fig.add_subplot(211)
        ax1.plot(t, P_true, 'k--', label='Классический P')
        ax1.plot(t, P_pred, label='PINN P')
        ax1.set_ylabel('P = |A|²')
        ax1.grid(alpha=0.3)
        ax1.legend()
        ax2 = fig.add_subplot(212, sharex=ax1)
        ax2.plot(t, N_true, 'k--', label='Классический N')
        ax2.plot(t, N_pred, label='PINN N')
        ax2.set_ylabel('N')
        ax2.set_xlabel('τ')
        ax2.grid(alpha=0.3)
        ax2.legend()
        fig.tight_layout()
        dlg.canvas.draw()
        dlg.set_errors(
            f'Устройство: {self.device.type.upper()}\n'
            f'RMSE P = {rmse_P:.3e}, RMSE N = {rmse_N:.3e}\n\n'
            f'Параметры модели:\n'
            f'  Скорость затухания фотонов (gamma_p) = {params["gamma_p"]:.4f} с⁻¹\n'
            f'  Скорость рекомбинации носителей (gamma_e) = {params["gamma_e"]:.4f} с⁻¹\n'
            f'  Параметр накачки (mu) = {params["mu"]:.4f}\n'
            f'  Коэффициент обратной связи зеркала (r_fb) = {params["r_fb"]:.4f}\n'
            f'  Фаза обратной связи (psi_fb) = {params["psi_fb"]:.4f} рад'
        )
        dlg.exec()

    def closeEvent(self, event):
        self.db.close()
        super().closeEvent(event)