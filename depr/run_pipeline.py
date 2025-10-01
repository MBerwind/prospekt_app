import subprocess

print("📄 Starte OCR...")
subprocess.run(["python", "ocr/ocr_v1.py"], check=True)

print("🛠️ Bearbeite OCR-Output...")
subprocess.run(["python", "ocr/handle_ocr_output.py"], check=True)

print("✅ Fertig!")
