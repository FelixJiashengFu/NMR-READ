pub mod a11y;
pub mod analysis;
pub mod app;
pub mod contours;
pub mod engine;
pub mod nodes;
pub mod plot;
pub mod trace_cache;

pub use app::NmrReadApp;

#[cfg(target_arch = "wasm32")]
pub fn start_wasm() -> Result<(), wasm_bindgen::JsValue> {
    use wasm_bindgen::JsCast;
    let web_options = eframe::WebOptions::default();
    let window = web_sys::window().ok_or_else(|| wasm_bindgen::JsValue::from_str("No window"))?;
    let document = window
        .document()
        .ok_or_else(|| wasm_bindgen::JsValue::from_str("No document"))?;
    let canvas = document
        .get_element_by_id("nmr_read_canvas")
        .ok_or_else(|| wasm_bindgen::JsValue::from_str("Missing #nmr_read_canvas"))?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;

    wasm_bindgen_futures::spawn_local(async move {
        let runner = eframe::WebRunner::new();
        let res = runner
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(NmrReadApp::new(cc)))),
            )
            .await;
        match res {
            Ok(()) => {
                if let Some(el) = document.get_element_by_id("loading") {
                    el.remove();
                }
            }
            Err(error) => show_startup_error(error),
        }
    });
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub fn show_startup_error(error: wasm_bindgen::JsValue) {
    use wasm_bindgen::JsCast;
    if let Some(el) = web_sys::window()
        .and_then(|win| win.document())
        .and_then(|doc| doc.get_element_by_id("loading"))
    {
        let _ = el.set_attribute("role", "alert");
        let _ = el.set_attribute("aria-live", "assertive");
        if let Ok(html_el) = el.clone().dyn_into::<web_sys::HtmlElement>() {
            let _ = html_el.style().set_property("pointer-events", "auto");
        }
        let detail = error.as_string().unwrap_or_else(|| format!("{error:?}"));
        el.set_text_content(Some(&format!("NMR-READ could not start: {detail}")));
    }
}
