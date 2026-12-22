// Text contrast as drawn. Token names and axe cannot judge text on gradients, glass and the horizon, so the text is
// made transparent, the page is photographed, and each text's own colour is compared with the median pixel behind it.
export async function textContrast(page) {
  const texts = await page.evaluate(() => {
    const cv = Object.assign(document.createElement('canvas'), { width: 1, height: 1 }).getContext('2d', { willReadFrequently: true });
    const rgba = (c) => { cv.clearRect(0, 0, 1, 1); cv.fillStyle = c; cv.fillRect(0, 0, 1, 1); const d = cv.getImageData(0, 0, 1, 1).data; return [d[0], d[1], d[2], d[3] / 255]; };
    const out = [];
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const el = n.parentElement;
      if (!n.data.trim() || !el.checkVisibility({ opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: true })) continue;
      // Exempt by WCAG 1.4.3: disabled controls and decoration. Text over a photo has its own backing or shadow.
      if (el.closest('[disabled],[aria-disabled="true"],[aria-hidden="true"],svg,option,.sr-only,.split-char')) continue;
      const range = document.createRange(); range.selectNodeContents(n);
      const b = range.getClientRects()[0];
      if (!b || b.width < 4 || b.height < 6 || b.x < 0 || b.y < 0 || b.right > innerWidth || b.bottom > innerHeight) continue;
      const hit = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
      if (!hit || !(el.contains(hit) || hit.contains(el))) continue;
      // Scrolled out of its box, even partly: the pixels there belong to another surface.
      let cut = false;
      for (let p = el; p && !cut; p = p.parentElement) {
        if (getComputedStyle(p).overflowY === 'visible') continue;
        const c = p.getBoundingClientRect();
        cut = b.y < c.y - 1 || b.bottom > c.bottom + 1;
      }
      if (cut) continue;
      const st = getComputedStyle(el);
      const color = rgba(st.webkitTextFillColor || st.color);
      for (let p = el; p; p = p.parentElement) color[3] *= Number(getComputedStyle(p).opacity);
      if (color[3] < 0.05) continue;                     // gradient-filled text
      const px = parseFloat(st.fontSize);
      out.push({ text: n.data.trim().slice(0, 40), cls: String(el.className).slice(0, 60), color, large: px >= 24 || (px >= 18.66 && Number(st.fontWeight) >= 700), box: [b.x, b.y, b.width, b.height] });
    }
    return out;
  });
  const hide = await page.addStyleTag({ content: '*{color:transparent!important;-webkit-text-fill-color:transparent!important;text-shadow:none!important;caret-color:transparent!important}' });
  const png = (await page.screenshot({ animations: 'disabled' })).toString('base64');
  await hide.evaluate((e) => e.remove());
  return page.evaluate(async ({ png, texts }) => {
    const img = await createImageBitmap(await (await fetch(`data:image/png;base64,${png}`)).blob());
    const cx = new OffscreenCanvas(img.width, img.height).getContext('2d', { willReadFrequently: true });
    cx.drawImage(img, 0, 0);
    const k = img.width / innerWidth;
    const lum = (c) => { const [r, g, b] = c.map((v) => { const s = v / 255; return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const mid = (a) => a.sort((x, y) => x - y)[a.length >> 1];
    return texts.map((t) => {
      const d = cx.getImageData(...t.box.map((v) => Math.max(1, Math.round(v * k)))).data;
      const bg = [0, 1, 2].map((c) => { const v = []; for (let i = c; i < d.length; i += 4) v.push(d[i]); return mid(v); });
      const fg = bg.map((v, i) => t.color[i] * t.color[3] + v * (1 - t.color[3]));
      const [a, b] = [lum(fg), lum(bg)].sort((x, y) => y - x);
      return { ...t, ratio: Math.round(((a + 0.05) / (b + 0.05)) * 100) / 100, need: t.large ? 3 : 4.5, fg: fg.map(Math.round).join(), bg: bg.join() };
    }).filter((t) => t.ratio < t.need);
  }, { png, texts });
}
