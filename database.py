import sqlite3
import sys
from pathlib import Path

if getattr(sys, 'frozen', False):
    DB_PATH = Path(sys.executable).parent / 'laser_models.db'
else:
    DB_PATH = Path(__file__).with_name('laser_models.db')


class LaserModel:
    def __init__(self, name='', comment='', gamma_p=4.0, gamma_e=0.03, mu=1.2,
                 r_fb=0.03, psi_fb=0.2 * 3.14159, P0=1e-4, N0=1.1, id=None):
        self.id = id
        self.name = name
        self.comment = comment
        self.gamma_p = float(gamma_p)
        self.gamma_e = float(gamma_e)
        self.mu = float(mu)
        self.r_fb = float(r_fb)
        self.psi_fb = float(psi_fb)
        self.P0 = float(P0)
        self.N0 = float(N0)

    def values(self):
        return (self.name, self.comment, self.gamma_p, self.gamma_e, self.mu,
                self.r_fb, self.psi_fb, self.P0, self.N0)


class Database:
    def __init__(self, path=None):
        self.__db = sqlite3.connect(str(path or DB_PATH))
        self.__db.execute('''
            CREATE TABLE IF NOT EXISTS laser_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                comment TEXT NOT NULL DEFAULT '',
                gamma_p REAL NOT NULL,
                gamma_e REAL NOT NULL,
                mu REAL NOT NULL,
                r_fb REAL NOT NULL,
                psi_fb REAL NOT NULL,
                P0 REAL NOT NULL,
                N0 REAL NOT NULL
            )
        ''')
        self.__db.commit()

    def all(self):
        rows = self.__db.execute(
            'SELECT id, name, comment, gamma_p, gamma_e, mu, r_fb, psi_fb, P0, N0 '
            'FROM laser_models ORDER BY id'
        ).fetchall()
        return [LaserModel(*row[1:], id=row[0]) for row in rows]

    def get_by_id(self, model_id):
        row = self.__db.execute(
            'SELECT id, name, comment, gamma_p, gamma_e, mu, r_fb, psi_fb, P0, N0 '
            'FROM laser_models WHERE id = ?',
            (model_id,)
        ).fetchone()
        if row:
            return LaserModel(*row[1:], id=row[0])
        return None

    def add(self, item):
        cursor = self.__db.execute(
            'INSERT INTO laser_models (name, comment, gamma_p, gamma_e, mu, r_fb, psi_fb, P0, N0) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            item.values()
        )
        self.__db.commit()
        item.id = cursor.lastrowid
        return item.id

    def update(self, item):
        self.__db.execute(
            'UPDATE laser_models SET name=?, comment=?, gamma_p=?, gamma_e=?, mu=?, '
            'r_fb=?, psi_fb=?, P0=?, N0=? WHERE id=?',
            item.values() + (item.id,)
        )
        self.__db.commit()

    def remove(self, item):
        self.__db.execute('DELETE FROM laser_models WHERE id = ?', (item.id,))
        self.__db.commit()

    def close(self):
        self.__db.close()