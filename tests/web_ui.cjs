// Browser regression: requested count, title cards/copy, and refresh-only history.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { chromium } = require(process.env.LOCAL_SHORTS_PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'static', 'index.html'));
  const server = http.createServer((request, response) => {
    response.writeHead(200, {'Content-Type': 'text/html; charset=utf-8'});
    response.end(html);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  let browser;
  try {
    // No graphics card: the video jobs on this PC need it.
    browser = await chromium.launch({headless: true, channel: 'msedge', args: ['--disable-gpu']});
    const context = await browser.newContext({permissions: ['clipboard-read', 'clipboard-write']});
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(() => localStorage.setItem('local-shorts-job-ids-v1', JSON.stringify(['a'.repeat(32)])));
    let submissions = 0;
    await page.route('**/api/jobs**', async route => {
      assert.equal(route.request().method(), 'POST', 'Refresh must not restore/poll historic jobs');
      const body = route.request().postDataJSON();
      assert.equal(body.top, 2);
      submissions += 1;
      await route.fulfill({status: 202, contentType: 'application/json', body: JSON.stringify({
        id: 'b'.repeat(32), video_id: 'AbCdEfGhI12', language: 'en', top: 2,
        status: 'done', elapsed_seconds: 10, completed_stages: 4, message: '2 of 2 requested clips ready.',
        clips: [1, 2].map(n => ({name: `clip${n}.mp4`, url: '/fixture.mp4', download_url: '/fixture.mp4',
          title: `Complete story ${n} 🎯`, title_options: [{text: `Complete story ${n} 🎯`, score: 9},
            {text: `A useful answer ${n} 💡`, score: 8}, {text: `The result ${n} ⚡`, score: 8}],
          title_download_url: `/clip${n}_title.txt`}))
      })});
    });
    await page.route('**/fixture.mp4', route => route.fulfill({status: 204, body: ''}));
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    assert.equal(await page.locator('.job').count(), 0);
    assert.equal(await page.evaluate(() => localStorage.getItem('local-shorts-job-ids-v1')), null);
    await page.locator('#url').fill('https://www.youtube.com/watch?v=AbCdEfGhI12');
    await page.locator('#language').selectOption('en');
    await page.locator('#top').fill('2');
    await page.locator('#submit').click();
    await page.locator('.clip-title').nth(1).waitFor();
    assert.equal(await page.locator('video').count(), 2);
    assert.equal(await page.locator('.clip-title').first().textContent(), 'Complete story 1 🎯');
    await page.locator('.copy-title').first().click();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'Complete story 1 🎯');
    assert.equal(await page.locator('.title-options li').count(), 6);
    await page.reload();
    assert.equal(await page.locator('.job').count(), 0);
    assert.equal(await page.locator('#empty').isVisible(), true);
    assert.equal(submissions, 1);
    assert.deepEqual(errors, []);
    console.log('PASS: two clip cards, generated emoji titles, copy title, refresh clears history.');

    // The Style choice (genre): a live hint for Auto, saved and restored like the other fields, sent with a run.
    const style = await context.newPage();
    const styleErrors = [];
    style.on('pageerror', error => styleErrors.push(error.message));
    const started = [];
    await style.route('**/api/autopilot', async route => {
      if (route.request().method() === 'POST') {
        started.push(route.request().postDataJSON());
        await route.fulfill({status: 429, contentType: 'application/json', body: JSON.stringify({detail: 'stop here'})});
      } else {
        await route.fulfill({status: 200, contentType: 'application/json', body: JSON.stringify({options: {claude: true}, runs: []})});
      }
    });
    await style.goto(`http://127.0.0.1:${server.address().port}/`);
    assert.equal(await style.locator('#auto-genre').inputValue(), 'auto');
    await style.locator('#niche').fill('ghost stories');
    assert.equal(await style.locator('#genre-hint').textContent(), 'Auto: Fear');
    await style.locator('#niche').fill('ocean mysteries');
    assert.equal(await style.locator('#genre-hint').textContent(), 'Auto: Explainer');
    await style.locator('#auto-genre').selectOption('explainer');  // Right for these words: nothing to say.
    assert.equal(await style.locator('#genre-hint').isVisible(), false);
    await style.locator('#niche').fill('creepy legends');
    assert.match(await style.locator('#genre-hint').textContent(), /reads like a true story/);
    assert.equal(await style.locator('#genre-hint').isVisible(), true);
    await style.locator('#auto-genre').selectOption('fear');
    assert.equal(await style.locator('#genre-hint').isVisible(), false);
    await style.reload();
    assert.equal(await style.locator('#auto-genre').inputValue(), 'fear');
    await style.locator('#niche').fill('ghost stories');
    await style.locator('#auto-run').click();
    await style.locator('#auto-error').waitFor();
    assert.equal(started.length, 1);
    assert.equal(started[0].genre, 'fear');
    assert.deepEqual(styleErrors, []);
    console.log('PASS: the Style choice shows its hint, is saved and restored, and is sent with the run.');
  } finally {
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
