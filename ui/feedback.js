// "Wrong?" correction, shared by overlay.html and pill.html. el: an empty container; where: "ov" | "pill" (which
// result Python keeps pending). Python stores only detector numbers, and only after the one-time consent.
function wrongBox(el, where) {
  const api = () => window.pywebview.api;
  let timer = null;
  function ask(text, choices, then) {
    clearTimeout(timer);
    el.replaceChildren(Object.assign(document.createElement("span"), { className: "label", textContent: text }));
    for (const [label, value] of choices) {
      const b = Object.assign(document.createElement("button"), { className: "chip", textContent: label });
      b.onclick = () => then(value); el.append(b);
    }
    el.hidden = false;
  }
  async function send(label, save) {
    const saved = await api().correct(label, save, where);
    ask(saved ? "Thanks, saved on this PC." : "Thanks.", [], null);
    timer = setTimeout(() => { el.hidden = true; }, 2500);
  }
  return {
    open() {
      ask("What is it really?", [["Made by a person", 0], ["AI-made", 1]], async label => {
        if (await api().feedback_consent() === true) return send(label, null);  // after "Not now" it asks again: the way back in
        ask(where === "pill" ? "Save on this PC? Only detector numbers, never the content."  // the pill is small
                             : "Save this correction on this PC to improve LiveLens? Only numbers from the detector are kept, never the picture, text or sound.",
            [["Save", true], ["Not now", false]], save => send(label, save));
      });
    },
    close() { clearTimeout(timer); el.hidden = true; el.replaceChildren(); },
  };
}
