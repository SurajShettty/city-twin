"""Retake the README screenshots. Run this after changing how the page looks.

Setup:  pip install playwright     (uses the Microsoft Edge already installed)
Run:    python docs/take_screenshots.py
"""
import sys
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).parent
sys.path.insert(0, str(DOCS.parent))
import gangavathi_twin as twin  # noqa: E402

PORT = 8123


def serve(key):
    city = twin.CITIES[key]
    graph = twin.add_segment_ids(twin.add_times(twin.load_graph(city)))
    app = twin.create_app(city, graph, twin.load_hospitals(city))
    server = uvicorn.Server(uvicorn.Config(app, port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.1)
    if not server.started:
        sys.exit(f"Could not start the app on port {PORT}.")
    return server, thread


def click_map(page, lat, lon):
    x, y = page.evaluate("""([lat, lon]) => {
        const point = map.latLngToContainerPoint([lat, lon]);
        const box = document.getElementById('map').getBoundingClientRect();
        return [point.x + box.x, point.y + box.y];
    }""", [lat, lon])
    page.mouse.click(x, y)


def save(page, name):
    page.mouse.move(5, 5)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(800)
    page.evaluate("document.getElementById('toast').hidden = true")
    page.screenshot(path=DOCS / f"{name}.png")
    print(f"Saved docs/{name}.png")


def close_worst(page, rank):
    page.click("#tab-weak")
    page.locator(".weak > button").nth(rank - 1).click()
    page.click(".weak.open .primary")


def gangavathi(page):
    click_map(page, 15.4560, 76.5010)
    click_map(page, 15.4259, 76.5290)
    page.wait_for_selector(".big")
    page.evaluate("toggleRoad(layers.get(weak[1].id))")
    page.wait_for_selector("#route-result .note")
    save(page, "directions")
    page.click("#closed-list button")
    page.click("#tab-access")
    save(page, "hospital-access")
    page.click("#tab-weak")
    page.locator(".weak > button").first.click()
    save(page, "weak-points")
    close_worst(page, 2)
    save(page, "closure")


def bangalore(page):
    page.click("#tab-access")
    save(page, "bangalore")


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge")
        for key, tour in (("gangavathi", gangavathi), ("bangalore", bangalore)):
            server, thread = serve(key)
            try:
                page = browser.new_page(viewport={"width": 1200, "height": 720})
                page.goto(f"http://127.0.0.1:{PORT}/")
                page.wait_for_function("reach !== null && weak.length > 0")
                tour(page)
                page.close()
            finally:
                server.should_exit = True
                thread.join()
        browser.close()


if __name__ == "__main__":
    main()
