const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require(process.env.LOCAL_SHORTS_PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  const url = process.argv[2];
  const browser = await chromium.launch({headless: true, channel: 'msedge'});
  try {
    const context = await browser.newContext({extraHTTPHeaders: {'X-Tunnel-Skip-AntiPhishing-Page': 'true'}});
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url, {waitUntil: 'networkidle', timeout: 60000});
    assert.equal(await page.title(), 'Local Shorts');
    await page.locator('#url').fill('https://example.com/not-youtube');
    await page.locator('#submit').click();
    await page.locator('#form-error').waitFor({state: 'visible'});
    assert.match(await page.locator('#form-error').innerText(), /YouTube/i);
    await page.screenshot({path: 'outputs/share-test/public-home.png', fullPage: true});
    await page.getByRole('link', {name: 'Open SEO Studio'}).click();
    await page.waitForFunction(() => document.getElementById('usage-note')?.textContent.includes('Local generation:'));
    await page.locator('#topic').fill('Growing basil at home');
    await page.locator('#script').fill('Plant basil in a pot with drainage. Give it sunlight and water when the soil feels dry.');
    await page.locator('#brief-options summary').click();
    await page.locator('#retain-history').uncheck();
    await page.locator('#generate').click();
    await page.locator('#keyword-rows tr').first().waitFor();
    assert.ok(await page.locator('#keyword-rows tr').count() > 0);
    await page.screenshot({path: 'outputs/share-test/public-seo.png', fullPage: true});
    assert.deepEqual(errors, []);
    if (fs.existsSync('outputs/public-share-test-result.json')) {
      const job = JSON.parse(fs.readFileSync('outputs/public-share-test-result.json'));
      await page.goto(url);
      await page.evaluate(clip => {
        const video = document.createElement('video');
        video.id = 'playback-test'; video.controls = true; video.muted = true;
        video.src = clip.url; document.body.append(video);
      }, job.clips[0]);
      await page.locator('#playback-test').evaluate(video => video.play());
      await page.waitForFunction(() => document.getElementById('playback-test').currentTime > 0);
      console.log('PASS real browser video decoding and playback');
    }
    console.log('PASS public browser UI, form validation, secure SEO session, keyword generation; no JavaScript errors');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
