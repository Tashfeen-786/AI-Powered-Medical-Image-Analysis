"""
Automated Playwright browser verification & genuine screenshot capture.
Connects to the REAL running Flask server at http://127.0.0.1:5000.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHOTS_DIR = PROJECT_ROOT / "screenshots"
SHOTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:5000"


def find_chromium_executable() -> str | None:
    candidates = [
        "/opt/playwright/browsers/chromium-1247/chrome-linux64/chrome",
        "/opt/playwright/browsers/chromium-1243/chrome-linux64/chrome",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def wait_settled(page, ms: int = 700):
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(ms)


def main():
    console_errors: list[str] = []
    failed_requests: list[str] = []
    captured: list[str] = []

    exec_path = find_chromium_executable()
    print(f"Launching Chromium: {exec_path or 'default playwright'}", flush=True)

    with sync_playwright() as p:
        launch_kwargs = {"headless": True}
        if exec_path:
            launch_kwargs["executable_path"] = exec_path
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(f"[{msg.type}] {msg.text}") if msg.type == "error" else None)
        page.on("response", lambda res: failed_requests.append(f"{res.status} {res.url}") if res.status >= 400 else None)

        def snap(fname: str, full_page: bool = False):
            page.evaluate("const t = document.getElementById('toast-container'); if (t) t.innerHTML = '';")
            page.wait_for_timeout(120)
            out = SHOTS_DIR / fname
            page.screenshot(path=str(out), full_page=full_page)
            captured.append(fname)
            print(f"  [CAPTURED] {fname} ({out.stat().st_size // 1024} KB)", flush=True)

        # 1. Homepage (full page + hero fold)
        page.goto(f"{BASE_URL}/", wait_until="networkidle")
        wait_settled(page, 900)
        assert "Developed by Mohammad Tashfeen" in page.content(), "Missing required developer credit!"
        assert "LESSON" not in page.content().upper(), "Forbidden text 'LESSON' found!"
        snap("01_Homepage.png", full_page=False)
        snap("01b_Homepage_Full.png", full_page=True)

        # 2. Login
        page.goto(f"{BASE_URL}/login", wait_until="networkidle")
        wait_settled(page, 500)
        snap("02_Login.png")

        # 3. Signup
        page.goto(f"{BASE_URL}/signup", wait_until="networkidle")
        wait_settled(page, 500)
        snap("03_Signup.png")

        # 4. Guest Access page -> Click Enter Workspace as Mohammad Tashfeen
        page.goto(f"{BASE_URL}/guest", wait_until="networkidle")
        wait_settled(page, 500)
        snap("04_Guest_Access.png")
        page.click("#guest-enter-btn")
        wait_settled(page, 1200)

        # 5. Dashboard (empty session state first? Actually let's capture AFTER running a real prediction? No, let's capture clean dashboard first, then update after!)
        assert "Mohammad Tashfeen" in page.content()
        snap("05_Dashboard.png", full_page=True)

        # 6. Dataset overview
        page.click('[data-nav="/dataset"]')
        wait_settled(page, 900)
        snap("06_Dataset_Overview.png", full_page=True)

        # 7. Upload page
        page.click('[data-nav="/upload"]')
        wait_settled(page, 900)
        snap("07_Image_Upload.png", full_page=False)

        # 8. Select real public PNEUMONIA sample -> Image Preview
        page.click('.sample-card[data-sample-id="pneumonia_01"]')
        wait_settled(page, 600)
        snap("08_Image_Preview.png", full_page=False)

        # 9. Run REAL AI Analysis (MobileNetV2 + Grad-CAM + Preprocessing)
        page.click("#btn-run-predict")
        page.wait_for_url(f"{BASE_URL}/predict", timeout=45000)
        wait_settled(page, 1000)
        assert "Model classification result" in page.content()
        snap("15_Prediction_Result.png", full_page=True)

        # 10. Preprocessing Lab (shows the live preprocessing of the analyzed image!)
        page.click('[data-nav="/preprocessing"]')
        wait_settled(page, 900)
        snap("09_Preprocessing.png", full_page=True)

        # 11. Model Comparison
        page.click('[data-nav="/comparison"]')
        wait_settled(page, 900)
        snap("13_Model_Comparison.png", full_page=True)

        # 12. Evaluation & Confusion Matrix
        page.click('[data-nav="/evaluation"]')
        wait_settled(page, 900)
        snap("16_Confusion_Matrix.png", full_page=True)

        # 13. Explainability (Grad-CAM live + precomputed)
        page.click('[data-nav="/explainability"]')
        wait_settled(page, 900)
        page.click("#btn-run-gc")
        page.wait_for_selector("#gc-live-output img", timeout=30000)
        wait_settled(page, 600)
        snap("18_Grad_CAM.png", full_page=True)

        # 14. Reports — generate a REAL report & capture
        page.click('[data-nav="/reports"]')
        wait_settled(page, 700)
        page.click('#gen-report-form button[type="submit"]')
        wait_settled(page, 900)
        snap("19_Reports.png", full_page=False)

        # 15. Profile
        page.click('[data-nav="/profile"]')
        wait_settled(page, 600)
        snap("20_Profile.png", full_page=False)

        # 16. Settings
        page.click('[data-nav="/settings"]')
        wait_settled(page, 600)
        snap("21_Settings.png", full_page=False)

        # 17. History (shows the real predictions we just ran!)
        page.click('[data-nav="/history"]')
        wait_settled(page, 600)
        snap("22_Prediction_History.png", full_page=False)

        # 18. Dashboard refreshed with real session prediction!
        page.click('[data-nav="/dashboard"]')
        wait_settled(page, 900)
        snap("05b_Dashboard_With_Activity.png", full_page=False)

        # 19. Mobile responsive check (390x844)
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(f"{BASE_URL}/", wait_until="networkidle")
        wait_settled(page, 600)
        snap("23_Mobile_Homepage.png", full_page=False)

        browser.close()

    # Also copy genuine Matplotlib model charts with standard numbered names for portfolio completeness
    chart_copies = [
        (PROJECT_ROOT / "outputs/charts/mobilenetv2_accuracy.png", "11_Training_Accuracy.png"),
        (PROJECT_ROOT / "outputs/charts/mobilenetv2_loss.png", "12_Training_Loss.png"),
        (PROJECT_ROOT / "outputs/charts/roc_curve_comparison.png", "17_ROC_Curve.png"),
        (PROJECT_ROOT / "outputs/charts/pr_curve_comparison.png", "17b_PR_Curve.png"),
    ]
    for src, dst_name in chart_copies:
        if src.exists():
            shutil.copy2(src, SHOTS_DIR / dst_name)
            captured.append(dst_name)

    report = {
        "base_url": BASE_URL,
        "screenshots_captured": len(captured),
        "files": captured,
        "console_errors": console_errors,
        "failed_requests": failed_requests,
    }
    (PROJECT_ROOT / "reports/browser_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== BROWSER TEST SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
