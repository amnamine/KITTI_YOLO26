import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import numpy as np

# Load YOLO26 KITTI model
model = YOLO('kitti.pt')  # Make sure kitti.pt is in the same folder or provide full path

# ---------- GUI ----------
class YOLOApp:
    def __init__(self, root):
        self.root = root
        self.root.title('🛰 YOLO26 KITTI Detector')  # Ice-themed title
        self.root.state('zoomed')  # Fullscreen
        self.root.configure(bg='#0f1e2f')  # Dark ice blue background

        # Title Label
        self.title_label = tk.Label(root, text='YOLO26 KITTI Object Detector',
                                    font=('Helvetica', 32, 'bold'),
                                    fg='white', bg='#0f1e2f')
        self.title_label.pack(pady=20)

        # Image display
        self.img_label = tk.Label(root, bg='#0f1e2f', bd=5, relief='ridge')
        self.img_label.pack(expand=True, padx=50, pady=10)

        # Frame for buttons
        self.btn_frame = tk.Frame(root, bg='#0f1e2f')
        self.btn_frame.pack(pady=20)

        btn_style = {
            'font': ('Helvetica', 14, 'bold'),
            'fg': 'white',
            'bg': '#4bc1f7',  # Ice blue
            'activebackground': '#2b9edb',
            'activeforeground': 'white',
            'bd': 0,
            'padx': 25,
            'pady': 12
        }

        self.load_btn = tk.Button(self.btn_frame, text='Load Image', command=self.load_image, **btn_style)
        self.load_btn.grid(row=0, column=0, padx=20)

        self.predict_btn = tk.Button(self.btn_frame, text='Predict', command=self.predict_image, **btn_style)
        self.predict_btn.grid(row=0, column=1, padx=20)

        self.reset_btn = tk.Button(self.btn_frame, text='Reset', command=self.reset_image, **btn_style)
        self.reset_btn.grid(row=0, column=2, padx=20)

        # Store image path and PhotoImage
        self.img_path = None
        self.display_img = None

    def load_image(self):
        self.img_path = filedialog.askopenfilename(filetypes=[('Image Files', '*.png *.jpg *.jpeg')])
        if self.img_path:
            img = Image.open(self.img_path)
            img.thumbnail((self.root.winfo_width()-100, self.root.winfo_height()-250))
            self.display_img = ImageTk.PhotoImage(img)
            self.img_label.config(image=self.display_img)

    def predict_image(self):
        if not self.img_path:
            messagebox.showwarning('No Image', 'Please load an image first!')
            return

        results = model(self.img_path)  # Run YOLO prediction
        results_img = results[0].plot()  # Annotated image in BGR

        # Convert BGR to RGB to preserve colors
        results_img = results_img[:, :, ::-1]
        img = Image.fromarray(results_img)
        img.thumbnail((self.root.winfo_width()-100, self.root.winfo_height()-250))
        self.display_img = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.display_img)

    def reset_image(self):
        self.img_label.config(image='')
        self.img_path = None
        self.display_img = None


# ---------- Run App ----------
root = tk.Tk()
app = YOLOApp(root)
root.mainloop()