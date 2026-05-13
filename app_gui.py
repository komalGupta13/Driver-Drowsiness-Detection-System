import customtkinter as ctk
import subprocess
import os

process = None
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class DrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Drowsiness Detection System")
        
        
        try:
            self.state('zoomed')
        except:
            self.geometry("800x600")

        # Center Container (Directly Placing it strictly in the mathematical center)
        self.center_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.center_frame.place(relx=0.5, rely=0.5, anchor="center")

        self.title_label = ctk.CTkLabel(
            self.center_frame, 
            text="Driver Monitoring System", 
            font=ctk.CTkFont(family="Helvetica", size=38, weight="bold")
        )
        self.title_label.pack(pady=(0, 5))

        self.subtitle_label = ctk.CTkLabel(
            self.center_frame, 
            text="Real-Time EAR & MAR Analysis", 
            font=ctk.CTkFont(family="Helvetica", size=18),
            text_color="gray"
        )
        self.subtitle_label.pack(pady=(0, 30))

        self.status_frame = ctk.CTkFrame(self.center_frame, fg_color="transparent")
        self.status_frame.pack(pady=10)

        self.status_indicator = ctk.CTkLabel(
            self.status_frame, 
            text="● SYSTEM STOPPED", 
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#ff4c4c"
        )
        self.status_indicator.pack()

        self.btn_frame = ctk.CTkFrame(self.center_frame, fg_color="transparent")
        self.btn_frame.pack(pady=30)

        self.start_btn = ctk.CTkButton(
            self.btn_frame, 
            text="START CAMERA", 
            command=self.start_system,
            font=ctk.CTkFont(weight="bold", size=16),
            fg_color="#00b894",  
            hover_color="#00a884",
            corner_radius=10,
            height=50,
            width=180
        )
        self.start_btn.grid(row=0, column=0, padx=15)

        self.stop_btn = ctk.CTkButton(
            self.btn_frame, 
            text="STOP CAMERA", 
            command=self.stop_system,
            font=ctk.CTkFont(weight="bold", size=16),
            fg_color="#d63031",  
            hover_color="#c0392b",
            corner_radius=10,
            height=50,
            width=180,
            state="disabled"
        )
        self.stop_btn.grid(row=0, column=1, padx=15)

        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def start_system(self):
        global process
        if process is None or process.poll() is not None:
            script_path = os.path.join("scripts", "3_drowsiness_system.py")
            process = subprocess.Popen(["python", script_path])
            
            self.status_indicator.configure(text="● SYSTEM RUNNING", text_color="#00ce84")
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")

    def stop_system(self):
        global process
        if process is not None and process.poll() is None:
            process.terminate()
            process = None
            
            self.status_indicator.configure(text="● SYSTEM STOPPED", text_color="#ff4c4c")
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")

    def on_closing(self):
        self.stop_system()
        self.destroy()

if __name__ == "__main__":
 app = DrowsinessApp()
app.mainloop()
 