import os
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

import warnings
warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]


class SongPopularityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Song Popularity Prediction - Arayüz")
        self.root.geometry("1350x850")
        self.root.minsize(1100, 720)

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.dataset_path = os.path.join(self.base_dir, "dataset.csv")

        self.figures = {}
        self.canvases = {}
        self._build_ui()

    # -----------------------------
    # ARAYUZ
    # -----------------------------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Song Popularity Prediction",
            font=("Arial", 19, "bold")
        ).pack(anchor="w")

        ttk.Label(
            header,
            text="Çıktılar solda, grafikler sağdaki sekmelerde görünür. İstediğin dağılım grafiği ilk sekmededir.",
            font=("Arial", 10)
        ).pack(anchor="w", pady=(2, 8))

        controls = ttk.Frame(main)
        controls.pack(fill="x", pady=(0, 8))

        self.run_btn = ttk.Button(controls, text="Analizi Çalıştır", command=self.run_analysis)
        self.run_btn.pack(side="left")

        ttk.Button(controls, text="dataset.csv Seç", command=self.choose_dataset).pack(side="left", padx=6)
        ttk.Button(controls, text="Özellik Dağılımını Ayrı Pencerede Aç", command=self.open_distribution_window).pack(side="left", padx=6)
        ttk.Button(controls, text="Çıktıyı Temizle", command=self.clear_output).pack(side="left", padx=6)

        self.status_var = tk.StringVar(value=f"Dataset: {self.dataset_path}")
        ttk.Label(controls, textvariable=self.status_var).pack(side="left", padx=12)

        paned = ttk.PanedWindow(main, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=2)
        paned.add(right, weight=5)

        ttk.Label(left, text="Program Çıktısı", font=("Arial", 12, "bold")).pack(anchor="w")

        text_area = ttk.Frame(left)
        text_area.pack(fill="both", expand=True, pady=(5, 0))

        self.output = tk.Text(text_area, wrap="word", font=("Consolas", 10))
        self.output.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(text_area, orient="vertical", command=self.output.yview)
        scroll.pack(side="right", fill="y")
        self.output.configure(yscrollcommand=scroll.set)

        ttk.Label(right, text="Grafikler", font=("Arial", 12, "bold")).pack(anchor="w")

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True, pady=(5, 0))

        self.tabs = {}
        for name in ["Özellik Dağılımları", "PDF Grafiği", "Kalibrasyon Grafiği", "ROC Eğrisi"]:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=name)
            self.tabs[name] = frame
            ttk.Label(frame, text="Analizi çalıştırınca grafik burada görünecek.", font=("Arial", 12)).pack(expand=True)

    def choose_dataset(self):
        path = filedialog.askopenfilename(
            title="dataset.csv dosyasını seç",
            filetypes=[("CSV dosyaları", "*.csv"), ("Tüm dosyalar", "*.*")]
        )
        if path:
            self.dataset_path = path
            self.base_dir = os.path.dirname(path)
            self.status_var.set(f"Dataset: {self.dataset_path}")
            self.write(f"Dataset seçildi: {self.dataset_path}")

    def write(self, text=""):
        self.output.insert("end", str(text) + "\n")
        self.output.see("end")
        self.root.update_idletasks()

    def clear_output(self):
        self.output.delete("1.0", "end")

    def clear_tab(self, tab_name):
        frame = self.tabs[tab_name]
        for widget in frame.winfo_children():
            widget.destroy()

    def put_figure_in_tab(self, tab_name, fig):
        self.clear_tab(tab_name)
        frame = self.tabs[tab_name]

        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        toolbar_frame = ttk.Frame(frame)
        toolbar_frame.pack(side="bottom", fill="x")
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()

        self.figures[tab_name] = fig
        self.canvases[tab_name] = canvas

    def open_distribution_window(self):
        if "Özellik Dağılımları" not in self.figures:
            messagebox.showwarning("Grafik yok", "Önce Analizi Çalıştır butonuna basmalısın.")
            return

        try:
            df = self.load_dataset()
            fig = self.create_feature_distribution_figure(df)
        except Exception:
            messagebox.showerror("Hata", "Grafik ayrı pencerede açılırken hata oluştu.")
            return

        win = tk.Toplevel(self.root)
        win.title("Müzik Özellikleri Dağılımı")
        win.geometry("1250x760")

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        toolbar_frame = ttk.Frame(win)
        toolbar_frame.pack(side="bottom", fill="x")
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()

    def load_dataset(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError("dataset.csv bulunamadı.")

        df = pd.read_csv(self.dataset_path)
        missing = [c for c in ["popularity"] + FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError("Dataset içinde eksik sütunlar var: " + ", ".join(missing))

        df = df.dropna()
        df["is_popular"] = (df["popularity"] >= 50).astype(int)
        return df

    def create_feature_distribution_figure(self, df):
        popular_df = df[df["is_popular"] == 1]
        unpopular_df = df[df["is_popular"] == 0]

        fig, axes = plt.subplots(3, 3, figsize=(15.8, 8.6))
        fig.suptitle(
            "Müzik Özellikleri Dağılımı: Popüler vs Popüler Değil",
            fontsize=20,
            fontweight="bold"
        )

        pretty_titles = {
            "danceability": "Danceability",
            "energy": "Energy",
            "loudness": "Loudness",
            "speechiness": "Speechiness",
            "acousticness": "Acousticness",
            "instrumentalness": "Instrumentalness",
            "liveness": "Liveness",
            "valence": "Valence",
            "tempo": "Tempo"
        }

        for ax, col in zip(axes.ravel(), FEATURE_COLS):
            ax.hist(unpopular_df[col], bins=30, alpha=0.45, label="Popüler Değil", color="#6FA0C8")
            ax.hist(popular_df[col], bins=30, alpha=0.45, label="Popüler", color="#FF806C")
            ax.set_title(pretty_titles[col], fontsize=13)
            ax.set_xlabel("Değer")
            ax.set_ylabel("Frekans")
            ax.grid(True, alpha=0.6)
            ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        return fig

   
    def run_analysis(self):
        self.run_btn.configure(state="disabled")
        self.status_var.set("Analiz çalışıyor...")
        self.clear_output()

        try:
            self.analysis()
            self.status_var.set(f"Tamamlandı: {self.dataset_path}")
            messagebox.showinfo("Tamamlandı", "Analiz tamamlandı. İstediğin grafik ilk sekmede gösterildi.")
        except Exception as e:
            self.write("HATA OLUŞTU:")
            self.write(traceback.format_exc())
            messagebox.showerror("Hata", str(e))
            self.status_var.set("Hata oluştu")
        finally:
            self.run_btn.configure(state="normal")

    def analysis(self):
        self.write("=" * 60)
        self.write("ADIM 1: VERİ YÜKLEME VE ÖN İŞLEME")
        self.write("=" * 60)

        df = self.load_dataset()
        self.write(f"Veri boyutu: {df.shape}")
        self.write("Popülerlik Eşiği: 50")
        self.write(df["is_popular"].value_counts(normalize=True).to_string())

        X = df[FEATURE_COLS]
        y = df["is_popular"]

        self.write("\n" + "=" * 60)
        self.write("EK GRAFİK: MÜZİK ÖZELLİKLERİ DAĞILIMI")
        self.write("=" * 60)

        fig_dist = self.create_feature_distribution_figure(df)
        feature_path = os.path.join(self.base_dir, "feature_distributions.png")
        fig_dist.savefig(feature_path, dpi=150, bbox_inches="tight")
        self.put_figure_in_tab("Özellik Dağılımları", fig_dist)
        self.notebook.select(self.tabs["Özellik Dağılımları"])
        self.write(f"→ feature_distributions.png kaydedildi: {feature_path}")
        self.write("→ Grafik arayüzde 'Özellik Dağılımları' sekmesine eklendi.")

        self.write("\n" + "=" * 60)
        self.write("ADIM 2: ÖZELLİKLERİN OLASILIK YOĞUNLUK FONKSİYONLARI (PDF)")
        self.write("=" * 60)

        tempo_popular = df[df["is_popular"] == 1]["tempo"]
        tempo_unpopular = df[df["is_popular"] == 0]["tempo"]

        mu_pop, sigma_pop = stats.norm.fit(tempo_popular)
        mu_unpop, sigma_unpop = stats.norm.fit(tempo_unpopular)

        self.write(f"Popüler Şarkıların Tempo Ortalaması (mu): {mu_pop:.2f}, Standart Sapması (sigma): {sigma_pop:.2f}")
        self.write(f"Popüler Olmayan Şarkıların Tempo Ortalaması (mu): {mu_unpop:.2f}, Standart Sapması (sigma): {sigma_unpop:.2f}")

        fig_pdf, ax_pdf = plt.subplots(figsize=(9, 5.5))
        x_axis = np.linspace(df["tempo"].min(), df["tempo"].max(), 100)
        ax_pdf.plot(x_axis, stats.norm.pdf(x_axis, mu_pop, sigma_pop), label="Popüler (Normal Dağılım PDF)", color="green", lw=2)
        ax_pdf.plot(x_axis, stats.norm.pdf(x_axis, mu_unpop, sigma_unpop), label="Popüler Değil (Normal Dağılım PDF)", color="red", lw=2)
        ax_pdf.hist(tempo_popular, bins=30, density=True, alpha=0.2, color="green")
        ax_pdf.hist(tempo_unpopular, bins=30, density=True, alpha=0.2, color="red")
        ax_pdf.set_title("Tempo Özelliğinin Sınıflara Göre Olasılık Yoğunluk Fonksiyonu (PDF)")
        ax_pdf.set_xlabel("Tempo (BPM)")
        ax_pdf.set_ylabel("Olasılık Yoğunluğu")
        ax_pdf.legend()
        fig_pdf.tight_layout()
        pdf_path = os.path.join(self.base_dir, "probability_density_function.png")
        fig_pdf.savefig(pdf_path, dpi=150, bbox_inches="tight")
        self.put_figure_in_tab("PDF Grafiği", fig_pdf)
        self.write(f"→ probability_density_function.png kaydedildi: {pdf_path}")

        self.write("\n" + "=" * 60)
        self.write("ADIM 3: MANUEL BAYES TEOREMİ UYGULAMASI")
        self.write("=" * 60)

        def manuel_bayes_tahmini(test_tempo):
            p_popular = len(tempo_popular) / len(df)
            p_unpopular = len(tempo_unpopular) / len(df)
            p_tempo_given_pop = stats.norm.pdf(test_tempo, mu_pop, sigma_pop)
            p_tempo_given_unpop = stats.norm.pdf(test_tempo, mu_unpop, sigma_unpop)
            p_tempo = (p_tempo_given_pop * p_popular) + (p_tempo_given_unpop * p_unpopular)
            p_popular_given_tempo = (p_tempo_given_pop * p_popular) / p_tempo
            return p_popular_given_tempo

        ornek_tempo = 120
        olasilik = manuel_bayes_tahmini(ornek_tempo)
        self.write(f"Matematiksel Bayes Sonucu: Temposu {ornek_tempo} olan bir şarkının popüler olma olasılığı: %{olasilik*100:.2f}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        self.write("\n" + "=" * 60)
        self.write("ADIM 5: MODELLERİN EĞİTİLMESİ VE OLASILIK KALİBRASYONU")
        self.write("=" * 60)

        models = {
            "Gaussian Naive Bayes": GaussianNB(),
            "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000)
        }

        results = {}

        for name, model in models.items():
            self.write(f"\n--- {name} Eğitiliyor ---")

            calibrated_model = CalibratedClassifierCV(model, method="sigmoid", cv=5)
            calibrated_model.fit(X_train_scaled, y_train)

            y_pred = calibrated_model.predict(X_test_scaled)
            y_prob = calibrated_model.predict_proba(X_test_scaled)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            brier = brier_score_loss(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)

            self.write(f"Doğruluk (Accuracy): {acc:.4f}")
            self.write(f"Brier Skoru (Olasılık Hatası): {brier:.4f} (0'a yakın olması istenir)")
            self.write(f"ROC AUC Skoru: {auc:.4f}")

            results[name] = {
                "model": calibrated_model,
                "y_prob": y_prob,
                "acc": acc,
                "brier": brier,
                "auc": auc
            }

        fig_cal, ax_cal = plt.subplots(figsize=(7.5, 5.8))
        ax_cal.plot([0, 1], [0, 1], "k:", label="Mükemmel Kalibrasyon")

        for name, res in results.items():
            fraction_of_positives, mean_predicted_value = calibration_curve(y_test, res["y_prob"], n_bins=10)
            ax_cal.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{name} (Brier: {res['brier']:.3f})")

        ax_cal.set_ylabel("Gerçekleşen Popülerlik Oranı")
        ax_cal.set_xlabel("Modelin Tahmin Ettiği Popülerlik Olasılığı")
        ax_cal.set_title("Olasılık Kalibrasyon Grafiği (Reliability Diagram)")
        ax_cal.legend(loc="lower right")
        fig_cal.tight_layout()
        cal_path = os.path.join(self.base_dir, "calibration_curves.png")
        fig_cal.savefig(cal_path, dpi=150, bbox_inches="tight")
        self.put_figure_in_tab("Kalibrasyon Grafiği", fig_cal)
        self.write(f"\n→ calibration_curves.png kaydedildi: {cal_path}")

        fig_roc, ax_roc = plt.subplots(figsize=(7.5, 5.8))
        ax_roc.plot([0, 1], [0, 1], "k--", label="Rastgele Tahmin (%50 İhtimal)")

        for name, res in results.items():
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.3f})")

        ax_roc.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate)")
        ax_roc.set_ylabel("Doğru Pozitif Oranı (True Positive Rate)")
        ax_roc.set_title("Olasılıksal Model Seçimi - ROC Eğrisi")
        ax_roc.legend(loc="lower right")
        fig_roc.tight_layout()
        roc_path = os.path.join(self.base_dir, "roc_curves.png")
        fig_roc.savefig(roc_path, dpi=150, bbox_inches="tight")
        self.put_figure_in_tab("ROC Eğrisi", fig_roc)
        self.write(f"→ roc_curves.png kaydedildi: {roc_path}")

        self.write("\n" + "=" * 60)
        self.write("PROJE OLASILIKSAL YAKLAŞIMA UYGUN OLARAK BAŞARIYLA TAMAMLANDI!")
        self.write("=" * 60)


if __name__ == "__main__":
    root = tk.Tk()
    app = SongPopularityApp(root)
    root.mainloop()
