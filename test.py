def predict_flower(self):
    path = filedialog.askopenfilename(filetypes=[("Img", "*.jpg *.png")])
    if not path: return
    self.display_image(path, self.lbl_img1)
    if not os.path.exists('models/flower_model.h5'): return

    try:
        model = tf.keras.models.load_model('models/flower_model.h5')
        img = tf.keras.utils.load_img(path, target_size=(160, 160))
        arr = (tf.keras.utils.img_to_array(img) / 127.5) - 1
        pred = model.predict(np.expand_dims(arr, 0))[0]  # 获取概率数组

        idx = np.argmax(pred)
        self.lbl_res1.configure(text=f"结果: {FLOWER_CLASS_NAMES[idx]}\n置信度: {pred[idx] * 100:.1f}%")
        self.db.save_flower_log(path, FLOWER_CLASS_NAMES[idx], pred[idx] * 100)

        # 绘制柱状图
        self.draw_chart(self.chart_frame1, FLOWER_CLASS_NAMES, pred, "各类别概率分布")
    except Exception as e:
        messagebox.showerror("Err", str(e))