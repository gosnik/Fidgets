#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    use eframe::egui;
    use fidgets_app::{
        app::{graphics, FidgetsApp, TITLE},
        options::{Options, HELP},
    };

    let default = env_logger::Env::default().default_filter_or("fidgets_app=info,warn");
    env_logger::Builder::from_env(default).init();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.iter().any(|argument| argument == "--help" || argument == "-h") {
        println!("{HELP}");
        return std::process::ExitCode::SUCCESS;
    }
    let options = match Options::from_arguments(arguments.into_iter()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n\n{HELP}");
            return std::process::ExitCode::from(2);
        }
    };
    let window = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 800.0]),
        wgpu_options: graphics(false),
        ..Default::default()
    };
    let start = |context: &eframe::CreationContext<'_>| {
        let app = FidgetsApp::new(context, options)?;
        Ok(Box::new(app) as Box<dyn eframe::App>)
    };
    match eframe::run_native(TITLE, window, Box::new(start)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use fidgets_app::{
        app::{graphics, FidgetsApp},
        options::Options,
    };
    use wasm_bindgen::JsCast;

    console_error_panic_hook::set_once();
    let _ = eframe::WebLogger::init(log::LevelFilter::Info);
    let document = web_sys::window().and_then(|window| window.document());
    let document = document.expect("a page");
    let query = document.location().and_then(|location| location.search().ok());
    let options = Options::from_query(&query.unwrap_or_default());
    let canvas = document.get_element_by_id("fidgets").expect("the canvas of the page");
    let canvas = canvas.dyn_into().expect("a canvas");
    let web = eframe::WebOptions { wgpu_options: graphics(options.webgl), ..Default::default() };
    wasm_bindgen_futures::spawn_local(async move {
        let start = |context: &eframe::CreationContext<'_>| {
            let app = FidgetsApp::new(context, options)?;
            Ok(Box::new(app) as Box<dyn eframe::App>)
        };
        let started = eframe::WebRunner::new().start(canvas, web, Box::new(start)).await;
        if let Some(status) = document.get_element_by_id("status") {
            match started {
                Ok(()) => status.remove(),
                Err(error) => {
                    status.set_text_content(Some(&format!("Fidgets can't start: {error:?}")));
                }
            }
        }
    });
}
