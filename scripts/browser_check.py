from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parents[1]
(root/'docs'/'images').mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1440,'height':1080},device_scale_factor=1)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:5000',wait_until='domcontentloaded')
    page.get_by_role('button',name='Bắt đầu giám sát').click()
    page.wait_for_function("document.querySelector('#state').textContent==='Cần kiểm tra'",timeout=18000)
    page.wait_for_selector('.event-card')
    assert page.locator('#alarm').is_visible()
    page.screenshot(path=str(root/'docs/images/dashboard.png'),full_page=True)
    page.locator('.event-card input').first.fill('Kiểm thử trình duyệt với cảnh tổng hợp')
    page.get_by_role('button',name='Xác nhận đúng').first.click()
    page.wait_for_function("document.querySelector('.badge').textContent==='Đã xác nhận'")
    with page.expect_download() as download:
        page.get_by_role('link',name='Xuất CSV').click()
    assert download.value.suggested_filename=='firewatch-events.csv'
    page.get_by_role('button',name='Dừng giám sát').click()
    page.wait_for_function("document.querySelector('#state').textContent==='Đã dừng'")
    page.select_option('#kind','file')
    page.set_input_files('#file',str(root/'data/demo_synthetic.avi'))
    page.wait_for_function("document.querySelector('#uploadState').textContent.startsWith('Đã tải:')")
    page.get_by_role('button',name='Bắt đầu giám sát').click()
    page.wait_for_function("document.querySelector('#sourceLabel').textContent.startsWith('Video')")
    page.get_by_role('button',name='Dừng giám sát').click()
    page.wait_for_function("document.querySelector('#state').textContent==='Đã dừng'")
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path=str(root/'docs/images/mobile.png'),full_page=True)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert not errors,errors
    print('BROWSER PASS: demo alert, event review, CSV download, video upload/start/stop, mobile overflow, no JS errors')
    browser.close()
