from PySide6.QtWidgets import QMenuBar, QMessageBox, QApplication
from PySide6.QtCore import Signal, Slot


class MainMenu(QMenuBar):
    add_requested = Signal()
    edit_requested = Signal()
    delete_requested = Signal()
    plot_pn_requested = Signal()
    plot_compare_requested = Signal()
    nn_info_requested = Signal()
    retrain_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        data_menu = self.addMenu('Данные')
        data_menu.addAction('Добавить модель лазера').triggered.connect(
            self.add_requested.emit)
        edit_action = data_menu.addAction('Редактировать модель лазера')
        edit_action.triggered.connect(self.edit_requested.emit)
        delete_action = data_menu.addAction('Удалить модель лазера')
        delete_action.triggered.connect(self.delete_requested.emit)

        graph_menu = self.addMenu('Графики')
        graph_menu.addAction('Графики P(τ) и N(τ) выбранной модели').triggered.connect(
            self.plot_pn_requested.emit)
        graph_menu.addAction('Сравнение PINN и классического метода').triggered.connect(
            self.plot_compare_requested.emit)

        nn_menu = self.addMenu('Нейросеть')
        nn_menu.addAction('Информация о нейросети').triggered.connect(
            self.nn_info_requested.emit)
        nn_menu.addAction('Переобучить нейросеть…').triggered.connect(
            self.retrain_requested.emit)

        help_menu = self.addMenu('Помощь')
        help_menu.addAction('О приложении').triggered.connect(self.about)
        help_menu.addAction('О QT').triggered.connect(self.about_qt)

        self.addAction('Выход').triggered.connect(self.quit_question)

        self.__edit_action = edit_action
        self.__delete_action = delete_action

    @Slot(bool)
    def set_selection_available(self, available):
        self.__edit_action.setEnabled(available)
        self.__delete_action.setEnabled(available)

    @Slot()
    def quit_question(self):
        answer = QMessageBox.question(
            self, 'Выход',
            'Вы действительно хотите выйти?',
            QMessageBox.Yes | QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            QApplication.quit()

    @Slot()
    def about(self):
        QMessageBox.about(
            self, 'О приложении',
            'Приложение моделирует динамику лазерной системы с обратной связью '
            '(P = |A|², N) с помощью физически-информированной нейронной сети (PINN).\n\n'
            'При первом запуске приложение генерирует датасет и обучает PINN '
            '(использует CUDA, если доступна, иначе CPU). При следующих запусках '
            'готовая модель сразу загружается с диска - обучение не выполняется.\n\n'
            'Меню «Данные» - управление моделями лазеров в SQLite.\n'
            'Меню «Графики» - P(τ) и N(τ) классическим методом и сравнение с PINN.\n'
            'Меню «Нейросеть» - сведения о PINN и принудительное переобучение.'
        )

    @Slot()
    def about_qt(self):
        QApplication.aboutQt()