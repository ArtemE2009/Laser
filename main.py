import sys
from Application import Application
from MainWindow import MainWindow


def main():
    app = Application(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())