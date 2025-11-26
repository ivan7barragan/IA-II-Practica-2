import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

#######################################################################
#                Practica No.2 Neurona ADALINE (LMS)                  #
#######################################################################

ALUMNO = "Carlos Ivan Barragan Gonzalez"
MAESTRO = "Julio Esteban Valdes Lopez"
CODIGO = "219293432"

# ------------------------------ ADALINE ------------------------------
class Adaline:
    """
    ADALINE con actualización tipo LMS (SGD por muestra).
    y en {-1, +1}; activación lineal, decisión por signo(salida).
    """
    def __init__(self, n_features, lr=0.01, random_state=42):
        rng = np.random.default_rng(random_state)
        self.w = rng.normal(0, 0.01, size=(n_features,))
        self.b = 0.0
        self.lr = lr
        self.loss_history = []

    def net_input(self, X):
        return np.dot(X, self.w) + self.b

    def activation(self, z):
        # ADALINE es lineal
        return z

    def predict(self, X):
        z = self.activation(self.net_input(X))
        return np.where(z >= 0.0, 1, -1)

    def fit_epoch(self, X, y, shuffle=True):
        """Una época de entrenamiento con SGD (LMS). Devuelve SSE de la época."""
        if X.shape[0] == 0:
            return 0.0
        idx = np.arange(X.shape[0])
        if shuffle:
            np.random.shuffle(idx)
        sse = 0.0
        for i in idx:
            xi = X[i]
            target = y[i]
            out = self.activation(self.net_input(xi))
            err = target - out
            # Regla LMS
            self.w += self.lr * err * xi
            self.b += self.lr * err
            sse += err**2
        self.loss_history.append(sse / X.shape[0])
        return sse

    def score(self, X, y):
        if X.shape[0] == 0:
            return 0.0
        y_hat = self.predict(X)
        return np.mean(y_hat == y)


# ------------------------------ APP UI ------------------------------
class AdalineApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ADALINE (LMS) con Interfaz Gráfica")
        self.geometry("1150x720")
        self.minsize(900, 600)
        self.configure(bg="black")
        self._init_styles()

        # Datos
        self.X = np.empty((0, 2), dtype=float)
        self.y = np.array([], dtype=int)

        # Modelo
        self.model = Adaline(n_features=2, lr=0.01)

        # UI
        self._build_plot()
        self._build_right_panel()
        self._redraw()

    def _init_styles(self):
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except:
            pass
        self.style.configure(".", background="black", foreground="white")
        self.style.configure("TFrame", background="black", foreground="white")
        self.style.configure("TLabelframe", background="black", foreground="white")
        self.style.configure("TLabelframe.Label", background="black", foreground="white")
        self.style.configure("TLabel", background="black", foreground="white")
        self.style.configure("TButton", background="black", foreground="white")
        self.style.map("TButton", background=[("active", "#222222")])
        self.style.configure("TRadiobutton", background="black", foreground="white")
        self.style.configure("TEntry", fieldbackground="black", foreground="white", insertcolor="white")
        self.style.map("TEntry", fieldbackground=[("readonly", "black"), ("disabled", "black")],
                       foreground=[("readonly", "white"), ("disabled", "white")])
        self.style.configure("TSeparator", background="#333333")

    def _build_right_panel(self):
        container = ttk.Frame(self)
        container.pack(side=tk.RIGHT, fill=tk.BOTH, padx=10, pady=10)

        self.right_canvas = tk.Canvas(container, bg="black", highlightthickness=0)
        vsb = ttk.Scrollbar(container, orient="vertical", command=self.right_canvas.yview)
        self.right_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill="y")
        self.right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.panel = ttk.Frame(self.right_canvas)
        self.canvas_window = self.right_canvas.create_window((0, 0), window=self.panel, anchor="nw")
        self.panel.bind("<Configure>", lambda e: self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all")))
        self.right_canvas.bind("<Configure>", lambda e: self.right_canvas.itemconfig(self.canvas_window, width=e.width))
        self.right_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Datos
        datos = ttk.LabelFrame(self.panel, text="Datos")
        datos.pack(fill="x", pady=5)
        fila1 = ttk.Frame(datos); fila1.pack(fill="x", pady=2)
        ttk.Label(fila1, text="Alumno:").pack(side=tk.LEFT)
        self.alumno_entry = ttk.Entry(fila1); self.alumno_entry.pack(side=tk.RIGHT, fill="x", expand=True, padx=4)
        self.alumno_entry.insert(0, ALUMNO); self.alumno_entry.state(["readonly"])
        fila2 = ttk.Frame(datos); fila2.pack(fill="x", pady=2)
        ttk.Label(fila2, text="Maestro:").pack(side=tk.LEFT)
        self.maestro_entry = ttk.Entry(fila2); self.maestro_entry.pack(side=tk.RIGHT, fill="x", expand=True, padx=4)
        self.maestro_entry.insert(0, MAESTRO); self.maestro_entry.state(["readonly"])
        fila3 = ttk.Frame(datos); fila3.pack(fill="x", pady=2)
        ttk.Label(fila3, text="Código:").pack(side=tk.LEFT)
        self.codigo_entry = ttk.Entry(fila3); self.codigo_entry.pack(side=tk.RIGHT, fill="x", expand=True, padx=4)
        self.codigo_entry.insert(0, CODIGO); self.codigo_entry.state(["readonly"])

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)

        # Estado
        estado = ttk.LabelFrame(self.panel, text="Estado")
        estado.pack(fill="x", pady=5)
        self.status = tk.Text(estado, height=11, width=36, bg="black", fg="white",
                              insertbackground="white", highlightthickness=0,
                              relief=tk.FLAT, wrap="word")
        self.status.pack(fill="both", expand=True, padx=2, pady=2)
        self.status.bind("<Key>", lambda e: "break")

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)

        # Clase a agregar con clic
        ttk.Label(self.panel, text="Clase a agregar (clic en el gráfico):").pack(anchor="w", pady=(0,4))
        self.class_var = tk.IntVar(value=1)
        ttk.Radiobutton(self.panel, text="Clase +1", variable=self.class_var, value=1).pack(anchor="w")
        ttk.Radiobutton(self.panel, text="Clase -1", variable=self.class_var, value=-1).pack(anchor="w")

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)

        # Parámetros de entrenamiento
        params = ttk.LabelFrame(self.panel, text="Parámetros de entrenamiento (ADALINE)")
        params.pack(fill="x", pady=5)
        rowp1 = ttk.Frame(params); rowp1.pack(fill="x", pady=2)
        ttk.Label(rowp1, text="Tasa de aprendizaje (lr):").pack(side=tk.LEFT)
        self.lr_entry = ttk.Entry(rowp1, width=10); self.lr_entry.insert(0, "0.01"); self.lr_entry.pack(side=tk.RIGHT)
        rowp2 = ttk.Frame(params); rowp2.pack(fill="x", pady=2)
        ttk.Label(rowp2, text="Épocas:").pack(side=tk.LEFT)
        self.epochs_entry = ttk.Entry(rowp2, width=10); self.epochs_entry.insert(0, "30"); self.epochs_entry.pack(side=tk.RIGHT)

        btns = ttk.Frame(self.panel); btns.pack(fill="x", pady=8)
        ttk.Button(btns, text="Entrenar (todas las épocas)", command=self.train_all).pack(fill="x", pady=2)
        ttk.Button(btns, text="Entrenar 1 época", command=self.train_one).pack(fill="x", pady=2)
        ttk.Button(btns, text="Reiniciar pesos", command=self.reset_weights).pack(fill="x", pady=2)
        ttk.Button(btns, text="Limpiar datos", command=self.clear_data).pack(fill="x", pady=2)

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)

        # Clasificar punto
        clf = ttk.LabelFrame(self.panel, text="Clasificar punto")
        clf.pack(fill="x", pady=5)
        row = ttk.Frame(clf); row.pack(fill="x", pady=2)
        ttk.Label(row, text="x1:").pack(side=tk.LEFT)
        self.x1_entry = ttk.Entry(row, width=10); self.x1_entry.pack(side=tk.LEFT, padx=4)
        row2 = ttk.Frame(clf); row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="x2:").pack(side=tk.LEFT)
        self.x2_entry = ttk.Entry(row2, width=10); self.x2_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(clf, text="Clasificar", command=self.classify_point).pack(fill="x", pady=4)

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)

        # Ruido y limpieza
        noise_box = ttk.LabelFrame(self.panel, text="Ruido y Limpieza")
        noise_box.pack(fill="x", pady=5)

        r1 = ttk.Frame(noise_box); r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="% flip etiquetas:").pack(side=tk.LEFT)
        self.noise_pct_entry = ttk.Entry(r1, width=8); self.noise_pct_entry.insert(0, "10"); self.noise_pct_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(noise_box, text="Agregar ruido a etiquetas", command=self.add_label_noise).pack(fill="x", pady=3)

        r2 = ttk.Frame(noise_box); r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="σ ruido puntos:").pack(side=tk.LEFT)
        self.noise_std_entry = ttk.Entry(r2, width=8); self.noise_std_entry.insert(0, "0.2"); self.noise_std_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(noise_box, text="Agregar ruido a puntos", command=self.add_point_noise).pack(fill="x", pady=3)

        ttk.Button(noise_box, text="Limpiar etiquetas con ADALINE", command=self.clean_with_adaline).pack(fill="x", pady=6)

        ttk.Separator(self.panel, orient="horizontal").pack(fill="x", pady=10)
        ttk.Label(self.panel, text="Consejo: haz clic en el gráfico para añadir puntos.").pack(anchor="w", pady=6)

    def _on_mousewheel(self, event):
        if self.focus_get() not in (self.x1_entry, self.x2_entry, self.lr_entry, self.epochs_entry,
                                    self.noise_pct_entry, self.noise_std_entry):
            self.right_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

    # ------------------- Plot -------------------
    def _build_plot(self):
        fig = Figure(figsize=(7.0, 6.0))
        fig.patch.set_facecolor("black")
        self.ax = fig.add_subplot(111)
        self.ax.set_facecolor("black")
        self.ax.set_xlabel("x1", color="white")
        self.ax.set_ylabel("x2", color="white")
        self.ax.set_title("ADALINE: Datos, Ruido y Frontera de decisión", color="white")
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)

    def _apply_dark_axes(self):
        self.ax.set_facecolor("black")
        self.ax.xaxis.label.set_color("white")
        self.ax.yaxis.label.set_color("white")
        self.ax.title.set_color("white")
        self.ax.tick_params(axis="x", colors="white")
        self.ax.tick_params(axis="y", colors="white")
        for spine in self.ax.spines.values():
            spine.set_color("white")

    def _get_axis_range(self, axis="x"):
        if self.X.shape[0] == 0:
            return (-5, 5) if axis == "x" else (-5, 5)
        margin = 0.6
        if axis == "x":
            return (float(np.min(self.X[:,0]) - margin), float(np.max(self.X[:,0]) + margin))
        else:
            return (float(np.min(self.X[:,1]) - margin), float(np.max(self.X[:,1]) + margin))

    def _redraw(self, info=None):
        self.ax.clear()
        self._apply_dark_axes()
        self.ax.set_xlabel("x1")
        self.ax.set_ylabel("x2")
        self.ax.set_title("ADALINE: Datos, Ruido y Frontera de decisión")

        # Datos
        if self.X.shape[0] > 0:
            X_pos = self.X[self.y == 1] if np.any(self.y == 1) else np.empty((0,2))
            X_neg = self.X[self.y == -1] if np.any(self.y == -1) else np.empty((0,2))
            if X_pos.size > 0:
                self.ax.scatter(X_pos[:,0], X_pos[:,1], marker="o", label="Clase +1")
            if X_neg.size > 0:
                self.ax.scatter(X_neg[:,0], X_neg[:,1], marker="x", label="Clase -1")

        # Frontera de decisión (w1*x1 + w2*x2 + b = 0)
        w1, w2 = self.model.w[0], self.model.w[1]
        b = self.model.b
        if abs(w2) > 1e-9:
            x_min, x_max = self._get_axis_range()
            xs = np.linspace(x_min, x_max, 200)
            ys = -(w1 / (w2 + 1e-12)) * xs - b / (w2 + 1e-12)
            self.ax.plot(xs, ys, linestyle="-", linewidth=2, label="Frontera (ADALINE)")
        else:
            if abs(w1) > 1e-9:
                x0 = -b / (w1 + 1e-12)
                y_min, y_max = self._get_axis_range(axis="y")
                self.ax.plot([x0, x0], [y_min, y_max], linestyle="-", linewidth=2, label="Frontera (ADALINE)")

        leg = self.ax.legend(loc="best")
        if leg:
            leg.get_frame().set_facecolor("black")
            leg.get_frame().set_edgecolor("white")
            for text in leg.get_texts():
                text.set_color("white")

        self.canvas.draw()

        # Métricas
        acc = self.model.score(self.X, self.y) if self.X.shape[0] > 0 else 0.0
        correct = int(acc * len(self.y)) if self.y.size else 0
        last_loss = self.model.loss_history[-1] if len(self.model.loss_history) > 0 else 0.0
        text = (
            f"Pesos: w = [{self.model.w[0]:+.4f}, {self.model.w[1]:+.4f}]\n"
            f"Sesgo:  b = {self.model.b:+.4f}\n"
            f"Datos:  {self.X.shape[0]} puntos\n"
            f"Aciertos (signo): {correct}/{len(self.y)}\n"
            f"Precisión (signo): {acc*100:.2f}%\n"
            f"Loss (MSE última época): {last_loss:.6f}\n"
        )
        if info:
            text += f"\n{info}"
        self.status.delete("1.0", tk.END)
        self.status.insert(tk.END, text)

    # ------------------- Callbacks -------------------
    def on_click(self, event):
        if event.xdata is None or event.ydata is None:
            return
        point = np.array([[event.xdata, event.ydata]])
        label = np.array([self.class_var.get()], dtype=int)
        self.X = np.vstack([self.X, point])
        self.y = np.append(self.y, label)
        self._redraw()

    def train_all(self):
        try:
            lr = float(self.lr_entry.get())
            epochs = int(self.epochs_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Parámetros inválidos.")
            return
        self.model.lr = lr
        total_sse = 0.0
        for _ in range(epochs):
            sse = self.model.fit_epoch(self.X, self.y, shuffle=True)
            total_sse += sse
        self._redraw(info=f"Entrenamiento completado ({epochs} épocas). SSE total: {total_sse:.4f}")

    def train_one(self):
        try:
            lr = float(self.lr_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Tasa de aprendizaje inválida.")
            return
        self.model.lr = lr
        sse = self.model.fit_epoch(self.X, self.y, shuffle=True)
        self._redraw(info=f"Entrenada 1 época. SSE: {sse:.4f}")

    def reset_weights(self):
        try:
            lr_val = float(self.lr_entry.get())
        except ValueError:
            lr_val = 0.01
        self.model = Adaline(n_features=2, lr=lr_val)
        self._redraw(info="Pesos reiniciados.")

    def clear_data(self):
        self.X = np.empty((0, 2), dtype=float)
        self.y = np.array([], dtype=int)
        self.model.loss_history.clear()
        self._redraw(info="Datos limpiados.")

    def classify_point(self):
        try:
            x1 = float(self.x1_entry.get())
            x2 = float(self.x2_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Coordenadas inválidas.")
            return
        out = float(self.model.activation(self.model.net_input(np.array([x1, x2]))))
        pred = 1 if out >= 0 else -1
        messagebox.showinfo("Clasificación",
                            f"Salida ADALINE (lineal): {out:+.4f}\nPredicción (signo): {pred} ({'+1' if pred==1 else '-1'})")

    # ----- Ruido -----
    def add_label_noise(self):
        if self.y.size == 0:
            messagebox.showinfo("Info", "No hay etiquetas para contaminar.")
            return
        try:
            pct = float(self.noise_pct_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Porcentaje inválido.")
            return
        pct = np.clip(pct, 0, 100)
        n_flip = int(round(self.y.size * pct / 100.0))
        if n_flip == 0:
            self._redraw(info="0 etiquetas volteadas.")
            return
        idx = np.arange(self.y.size)
        np.random.shuffle(idx)
        flip_idx = idx[:n_flip]
        self.y[flip_idx] *= -1
        self._redraw(info=f"Ruido de etiquetas: se voltearon {n_flip} etiquetas ({pct:.1f}%).")

    def add_point_noise(self):
        if self.X.shape[0] == 0:
            messagebox.showinfo("Info", "No hay puntos para contaminar.")
            return
        try:
            std = float(self.noise_std_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Desviación estándar inválida.")
            return
        if std < 0:
            messagebox.showerror("Error", "σ debe ser >= 0.")
            return
        noise = np.random.normal(0.0, std, size=self.X.shape)
        self.X = self.X + noise
        self._redraw(info=f"Ruido Gaussiano agregado a puntos (σ={std}).")

    def clean_with_adaline(self):
        """‘Limpia’ las etiquetas tomando el signo de la salida continua de ADALINE."""
        if self.X.shape[0] == 0:
            messagebox.showinfo("Info", "No hay datos que limpiar.")
            return
        y_cont = self.model.activation(self.model.net_input(self.X))
        y_new = np.where(y_cont >= 0.0, 1, -1)
        changes = int(np.sum(self.y != y_new))
        self.y = y_new.astype(int)
        self._redraw(info=f"Etiquetas limpiadas con ADALINE. Cambios: {changes}.")

if __name__ == "__main__":
    app = AdalineApp()
    app.mainloop()

