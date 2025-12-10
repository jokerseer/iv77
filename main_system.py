import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os
import math
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from db_manager import DBManager

# ----------------- PyTorch 核心组件 -----------------
import torch
import torch.nn as nn
from torchvision import transforms


# Fashion-MNIST PyTorch 模型结构
# (必须与 train_scene3_torch.py 中的定义完全一致)
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2))
        self.fc = nn.Sequential(
            nn.Linear(64 * 6 * 6, 600),
            nn.Dropout(0.25),
            nn.Linear(600, 120),
            nn.Linear(120, 10))

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


# ---------------------------------------------------

# ----------------- 全局配置 -----------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")
# 设置字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 类别名称
FASHION_CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
FLOWER_CLASS_NAMES = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
# Titanic 统计数据 (用于标准化)
TITANIC_STATS = {'Pclass': (2.3086, 0.8360), 'Sex': (0.3524, 0.4777),
                 'Age': (29.3615, 13.0196), 'Fare': (2.9622, 0.9690),
                 'Title': (1.7283, 1.0300), 'FamilySize': (1.9046, 1.6134),
                 'IsAlone': (0.6026, 0.4893), 'Deck': (0.6430, 1.4530),
                 'Embarked': (0.3613, 0.6356)}


class IntegratedSystem(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("深度学习综合系统 v6.2 (PyTorch旗舰版)")
        self.geometry("1100x850")

        # 1. 初始化数据库
        try:
            self.db = DBManager()
        except Exception as e:
            print(f"数据库初始化失败: {e}")
            self.db = None

        # 2. 预加载 PyTorch 模型
        self.fashion_model_torch = self._load_fashion_model_torch()

        # 3. 界面布局
        self.top_bar = ctk.CTkFrame(self, height=50)
        self.top_bar.pack(side="top", fill="x", padx=10, pady=5)
        ctk.CTkButton(self.top_bar, text="查看历史记录 & 导出数据", command=self.open_history_window, width=200).pack(
            side="right")

        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(pady=10, padx=20, fill="both", expand=True)
        self.tabview.add("花卉分类")
        self.tabview.add("Titanic预测")
        self.tabview.add("服饰分类")
        self.tabview.add("回归预测")

        self.setup_scene1()
        self.setup_scene2()
        self.setup_scene3()
        self.setup_scene4()

    def _load_fashion_model_torch(self):
        """加载 PyTorch 模型"""
        model_path = 'models/fashion_model_torch.pth'
        if not os.path.exists(model_path):
            print(f"警告：未找到文件 {model_path}")
            return None
        try:
            device = torch.device('cpu')
            model = FashionCNN().to(device)
            # 加载权重
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()  # 极其重要：评估模式
            print("PyTorch 模型加载成功")
            return model
        except Exception as e:
            print(f"PyTorch 加载异常: {e}")
            return None

    # ================= 场景1: 花卉分类 (TensorFlow) =================
    def setup_scene1(self):
        tab = self.tabview.tab("花卉分类")
        left_frame = ctk.CTkFrame(tab)
        left_frame.pack(side="left", fill="y", padx=20, pady=20)

        ctk.CTkButton(left_frame, text="上传图片", command=self.predict_flower).pack(pady=20)
        self.lbl_img1 = ctk.CTkLabel(left_frame, text="[预览]", width=200, height=200)
        self.lbl_img1.pack(pady=10)
        self.lbl_res1 = ctk.CTkLabel(left_frame, text="等待识别...", font=("Arial", 16))
        self.lbl_res1.pack(pady=20)
        self.chart_frame1 = ctk.CTkFrame(tab)
        self.chart_frame1.pack(side="right", fill="both", expand=True, padx=20, pady=20)

    def predict_flower(self):
        path = filedialog.askopenfilename(filetypes=[("Img", "*.jpg *.png")])
        if not path: return
        self.display_image(path, self.lbl_img1)

        if not os.path.exists('models/flower_model.h5'):
            self.show_error("未找到 models/flower_model.h5")
            return
        try:
            model = tf.keras.models.load_model('models/flower_model.h5')
            # 预处理：Resize
            img = tf.keras.utils.load_img(path, target_size=(160, 160))
            img_arr = tf.keras.utils.img_to_array(img)
            img_arr = tf.expand_dims(img_arr, 0)
            # 注意：如果模型包含 Rescaling 层，则不需要手动归一化

            predictions = model.predict(img_arr)
            class_idx = np.argmax(predictions[0])
            confidence = 100 * np.max(predictions[0])
            label = FLOWER_CLASS_NAMES[class_idx] if class_idx < len(FLOWER_CLASS_NAMES) else str(class_idx)

            self.lbl_res1.configure(text=f"结果: {label}\n置信度: {confidence:.1f}%")
            if self.db: self.db.save_flower_log(path, label, confidence)
            self.draw_chart(self.chart_frame1, FLOWER_CLASS_NAMES, predictions[0], "概率分布")
        except Exception as e:
            self.show_error(str(e))

    # ================= 场景2: Titanic预测 (TensorFlow) =================
    def setup_scene2(self):
        tab = self.tabview.tab("Titanic预测")
        left_frame = ctk.CTkFrame(tab)
        left_frame.pack(side="left", fill="y", padx=20, pady=20)

        self.entry_p = self.add_input(left_frame, "客舱 (1,2,3):", "3")
        self.entry_s = self.add_input(left_frame, "性别 (0男,1女):", "0")
        self.entry_a = self.add_input(left_frame, "年龄:", "22")

        ctk.CTkButton(left_frame, text="预测", command=self.predict_titanic).pack(pady=20)
        self.lbl_res2 = ctk.CTkLabel(left_frame, text="...", font=("Arial", 18, "bold"))
        self.lbl_res2.pack()
        self.chart_frame2 = ctk.CTkFrame(tab)
        self.chart_frame2.pack(side="right", fill="both", expand=True, padx=20, pady=20)

    def predict_titanic(self):
        if not os.path.exists('models/titanic_model.h5'):
            self.show_error("未找到 models/titanic_model.h5")
            return
        try:
            p, s, a = float(self.entry_p.get()), float(self.entry_s.get()), float(self.entry_a.get())

            # 自动补全特征
            fare = {1: 4.5, 2: 3.0}.get(p, 2.0)
            title = 2 if s == 1 else 1
            family = 1

            raw = [p, s, a, fare, title, family]
            names = ['Pclass', 'Sex', 'Age', 'Fare', 'Title', 'FamilySize']

            # 标准化
            scaled = [(v - TITANIC_STATS[n][0]) / TITANIC_STATS[n][1] for i, (v, n) in enumerate(zip(raw, names))]

            model = tf.keras.models.load_model('models/titanic_model.h5')
            prob = model.predict(np.array([scaled]))[0][0]

            self.lbl_res2.configure(text=f"生存率: {prob * 100:.1f}%", text_color="green" if prob > 0.5 else "red")
            if self.db: self.db.save_titanic_log(p, s, a, prob)
            self.draw_pie(self.chart_frame2, [prob, 1 - prob], ['幸存', '遇难'])
        except Exception as e:
            self.show_error(str(e))

    # ================= 场景3: 服饰分类 (PyTorch 核心修复) =================
    def setup_scene3(self):
        tab = self.tabview.tab("服饰分类")
        left_frame = ctk.CTkFrame(tab)
        left_frame.pack(side="left", fill="y", padx=20, pady=20)

        ctk.CTkButton(left_frame, text="选择图片", command=self.predict_fashion).pack(pady=20)
        self.lbl_img3 = ctk.CTkLabel(left_frame, text="[预览]", width=200, height=200)
        self.lbl_img3.pack()
        self.lbl_res3 = ctk.CTkLabel(left_frame, text="...", font=("Arial", 16))
        self.lbl_res3.pack(pady=10)

        self.chart_frame3 = ctk.CTkFrame(tab)
        self.chart_frame3.pack(side="right", fill="both", expand=True, padx=20, pady=20)

    def predict_fashion(self):
        path = filedialog.askopenfilename()
        if not path: return
        self.display_image(path, self.lbl_img3)

        if not self.fashion_model_torch:
            self.show_error("PyTorch模型未加载！请确保 models/fashion_model_torch.pth 存在。")
            return

        try:
            # 1. 预处理：读取并转灰度
            img = Image.open(path).convert('L')
            # 强制调整为 28x28 (符合 Fashion-MNIST)
            img = img.resize((28, 28))
            img_arr = np.array(img)

            # 2. 关键优化：自动反色
            # Fashion-MNIST 数据集是黑底白字。
            # 如果图片平均亮度 > 127 (偏亮，即白底)，则执行反色 -> 黑底
            if img_arr.mean() > 127.5:
                img_arr = 255.0 - img_arr
                # 将反色后的图片转回 PIL Image，以便传给 transforms
                img = Image.fromarray(img_arr.astype('uint8'))

            # 3. 预处理流水线 (必须与训练时一致)
            # train_scene3_torch.py 中使用了 ToTensor + Normalize((0.5,), (0.5,))
            transform = transforms.Compose([
                transforms.ToTensor(),  # 自动归一化到 [0, 1]
                transforms.Normalize((0.5,), (0.5,))  # 标准化到 [-1, 1]
            ])

            img_tensor = transform(img).unsqueeze(0)  # 增加 Batch 维度 -> (1, 1, 28, 28)

            # 4. PyTorch 推理
            with torch.no_grad():
                output = self.fashion_model_torch(img_tensor)
                # 计算 Softmax 概率
                probabilities = torch.softmax(output, dim=1).squeeze().numpy()

            class_id = np.argmax(probabilities)
            confidence = np.max(probabilities) * 100

            self.lbl_res3.configure(text=f"结果: {FASHION_CLASS_NAMES[class_id]}\n置信度: {confidence:.1f}%")
            if self.db: self.db.save_fashion_log(path, FASHION_CLASS_NAMES[class_id])

            self.draw_chart(self.chart_frame3, FASHION_CLASS_NAMES, probabilities, "服饰类别概率")

        except Exception as e:
            self.show_error(f"PyTorch 推理出错: {e}")

    # ================= 场景4: 回归预测 (TensorFlow) =================
    def setup_scene4(self):
        tab = self.tabview.tab("回归预测")
        ctk.CTkLabel(tab, text="公式: y = 2x1 + 3x2^2 - 5sin(x3)", font=("Consolas", 14)).pack(pady=20)
        self.entry_reg = ctk.CTkEntry(tab, width=250, placeholder_text="输入: 1.0, 2.0, 3.14")
        self.entry_reg.insert(0, "1.0, 2.0, 3.14")
        self.entry_reg.pack(pady=10)
        ctk.CTkButton(tab, text="计算", command=self.predict_reg).pack(pady=10)
        self.lbl_res4 = ctk.CTkLabel(tab, text="...", font=("Arial", 20, "bold"), text_color="#2DC653")
        self.lbl_res4.pack(pady=20)
        self.lbl_real4 = ctk.CTkLabel(tab, text="", text_color="gray")
        self.lbl_real4.pack()

    def predict_reg(self):
        if not os.path.exists('models/regression_model.h5'):
            self.show_error("未找到 models/regression_model.h5")
            return
        try:
            vals = [float(x) for x in self.entry_reg.get().replace('，', ',').split(',')]
            if len(vals) != 3: raise ValueError("需要3个参数")

            model = tf.keras.models.load_model('models/regression_model.h5', compile=False)
            input_arr = np.array([vals]) / 5.0  # 归一化
            pred = model.predict(input_arr)[0][0]

            real_val = 2 * vals[0] + 3 * (vals[1] ** 2) - 5 * math.sin(vals[2])
            self.lbl_res4.configure(text=f"预测值: {pred:.4f}")
            self.lbl_real4.configure(text=f"理论值: {real_val:.4f} | 误差: {abs(real_val - pred):.4f}")
            if self.db: self.db.save_regression_log(str(vals), pred)
        except Exception as e:
            self.show_error(f"计算失败: {e}")

    # --- 通用辅助函数 ---
    def draw_chart(self, frame, x, y, title):
        for widget in frame.winfo_children(): widget.destroy()
        fig = plt.Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        if len(x) > 5:  # 只显示Top5
            indices = np.argsort(y)[::-1][:5]
            x = [x[i] for i in indices]
            y = [y[i] for i in indices]
        ax.bar(x, y, color=['#4c72b0', '#55a868', '#c44e52', '#8172b3', '#ccb974'])
        ax.set_title(title)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw_pie(self, frame, data, labels):
        for widget in frame.winfo_children(): widget.destroy()
        fig = plt.Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        ax.pie(data, labels=labels, autopct='%1.1f%%', colors=['#2DC653', '#E5383B'])
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def open_history_window(self):
        if not self.db: return
        win = ctk.CTkToplevel(self)
        win.title("历史记录")
        win.geometry("800x500")

        top = ctk.CTkFrame(win)
        top.pack(fill="x", padx=10, pady=10)
        combo = ctk.CTkComboBox(top, values=["flower_logs", "titanic_logs", "fashion_logs", "regression_logs"])
        combo.pack(side="left", padx=10)

        tree_frame = ctk.CTkFrame(win)
        tree_frame.pack(fill="both", expand=True, padx=10)
        tree = ttk.Treeview(tree_frame, show="headings")
        tree.pack(side="left", fill="both", expand=True)

        def load():
            df = self.db.fetch_logs(combo.get())
            tree['columns'] = list(df.columns)
            for c in df.columns: tree.heading(c, text=c)
            for i in tree.get_children(): tree.delete(i)
            for _, r in df.iterrows(): tree.insert("", "end", values=list(r))

        def export():
            path = filedialog.asksaveasfilename(defaultextension=".csv")
            if path:
                self.db.export_to_csv(combo.get(), path)
                messagebox.showinfo("成功", "导出完成")

        ctk.CTkButton(top, text="查询", command=load).pack(side="left", padx=5)
        ctk.CTkButton(top, text="导出", command=export, fg_color="green").pack(side="left", padx=5)

    def add_input(self, parent, text, default):
        ctk.CTkLabel(parent, text=text).pack(pady=5)
        e = ctk.CTkEntry(parent)
        e.pack(pady=5)
        e.insert(0, default)
        return e

    def display_image(self, path, lbl):
        try:
            img = Image.open(path)
            img.thumbnail((200, 200))
            tk_img = ctk.CTkImage(img, size=img.size)
            lbl.configure(image=tk_img, text="")
        except:
            pass

    def show_error(self, msg):
        messagebox.showerror("错误", msg)


if __name__ == "__main__":
    try:
        import torch
    except ImportError:
        messagebox.showerror("环境错误", "未安装 PyTorch，无法运行服饰分类。请 pip install torch")
    app = IntegratedSystem()
    app.mainloop()