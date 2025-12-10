import sqlite3
import datetime
import os
import pandas as pd

class DBManager:
    def __init__(self, db_path="database/system_data.db"):
        folder = os.path.dirname(db_path)
        if folder and not os.path.exists(folder):
            os.makedirs(folder)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        # 场景1
        cursor.execute('CREATE TABLE IF NOT EXISTS flower_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, image_path TEXT, predicted_class TEXT, confidence REAL, timestamp DATETIME)')
        # 场景2
        cursor.execute('CREATE TABLE IF NOT EXISTS titanic_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, pclass INTEGER, sex INTEGER, age REAL, survived_prob REAL, timestamp DATETIME)')
        # 场景3
        cursor.execute('CREATE TABLE IF NOT EXISTS fashion_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, image_path TEXT, predicted_class TEXT, timestamp DATETIME)')
        # 场景4
        cursor.execute('CREATE TABLE IF NOT EXISTS regression_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, input_data TEXT, output_value REAL, timestamp DATETIME)')
        self.conn.commit()

    # --- 写入方法 (保持不变) ---
    def save_flower_log(self, image_path, pred_class, confidence):
        self.conn.execute("INSERT INTO flower_logs (image_path, predicted_class, confidence, timestamp) VALUES (?, ?, ?, ?)", (image_path, pred_class, float(confidence), datetime.datetime.now()))
        self.conn.commit()

    def save_titanic_log(self, pclass, sex, age, prob):
        self.conn.execute("INSERT INTO titanic_logs (pclass, sex, age, survived_prob, timestamp) VALUES (?, ?, ?, ?, ?)", (pclass, sex, age, float(prob), datetime.datetime.now()))
        self.conn.commit()

    def save_fashion_log(self, image_path, pred_class):
        self.conn.execute("INSERT INTO fashion_logs (image_path, predicted_class, timestamp) VALUES (?, ?, ?)", (image_path, pred_class, datetime.datetime.now()))
        self.conn.commit()

    def save_regression_log(self, input_str, output_val):
        self.conn.execute("INSERT INTO regression_logs (input_data, output_value, timestamp) VALUES (?, ?, ?)", (input_str, float(output_val), datetime.datetime.now()))
        self.conn.commit()

    # --- 新增：查询与导出 ---
    def fetch_logs(self, table_name):
        """获取某张表的所有记录"""
        return pd.read_sql_query(f"SELECT * FROM {table_name} ORDER BY timestamp DESC", self.conn)

    def export_to_csv(self, table_name, save_path):
        """导出记录到 CSV"""
        df = self.fetch_logs(table_name)
        df.to_csv(save_path, index=False, encoding='utf-8-sig') # utf-8-sig 解决Excel中文乱码

    def close(self):
        self.conn.close()