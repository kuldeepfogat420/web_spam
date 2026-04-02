import sqlite3
conn = sqlite3.connect('my_database.db')
cor = conn.cursor() 

cor.execute("""CREATE TABLE IF NOT EXISTS users
            (id, INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT)""")

cor.commit()