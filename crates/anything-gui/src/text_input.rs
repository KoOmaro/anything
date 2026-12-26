use eframe::egui;

pub fn context_menu(ui: &mut egui::Ui, output: &egui::text_edit::TextEditOutput) {
    let id = output.response.id;
    let mut paste = false;
    output.response.context_menu(|ui| {
        if ui.button("Paste").clicked() {
            paste = true;
            ui.close();
        }
    });
    if paste {
        ui.memory_mut(|m| m.request_focus(id));
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::RequestPaste);
    }
}
