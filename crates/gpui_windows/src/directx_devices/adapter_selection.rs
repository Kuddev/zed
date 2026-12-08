pub(super) fn is_software_adapter(software_flag: bool, vendor_id: u32, device_id: u32) -> bool {
    // The primary Microsoft Basic Render Driver can have outputs without setting
    // DXGI_ADAPTER_FLAG_SOFTWARE when the display driver is missing or disabled.
    software_flag || (vendor_id == 0x1414 && device_id == 0x008c)
}

pub(super) fn select_adapter<T, D>(
    mut adapters: Vec<(bool, T)>,
    mut create_device: impl FnMut(T) -> Option<D>,
) -> Option<D> {
    // RD Session Host can enumerate the software renderer before usable GPUs.
    // Stable ordering retains the display adapter preference within each group.
    adapters.sort_by_key(|(software, _)| *software);
    adapters
        .into_iter()
        .find_map(|(_, adapter)| create_device(adapter))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_default_software_does_not_hide_usable_hardware() {
        let mut attempted = Vec::new();
        let selected = select_adapter(
            vec![(true, "remote software"), (false, "hardware")],
            |name| {
                attempted.push(name);
                Some(name)
            },
        );
        assert_eq!(selected, Some("hardware"));
        assert_eq!(attempted, ["hardware"]);
    }

    #[test]
    fn unavailable_first_hardware_tries_other_hardware_before_software() {
        let mut attempted = Vec::new();
        let selected = select_adapter(
            vec![
                (true, "software"),
                (false, "unsupported"),
                (false, "hardware"),
            ],
            |name| {
                attempted.push(name);
                (name != "unsupported").then_some(name)
            },
        );
        assert_eq!(selected, Some("hardware"));
        assert_eq!(attempted, ["unsupported", "hardware"]);
    }

    #[test]
    fn software_remains_available_when_all_hardware_fails() {
        let mut attempted = Vec::new();
        let selected = select_adapter(vec![(true, "software"), (false, "hardware")], |name| {
            attempted.push(name);
            (name == "software").then_some(name)
        });
        assert_eq!(selected, Some("software"));
        assert_eq!(attempted, ["hardware", "software"]);
    }

    #[test]
    fn hardware_display_order_is_preserved() {
        let selected = select_adapter(vec![(false, "display"), (false, "other")], Some);
        assert_eq!(selected, Some("display"));
    }

    #[test]
    fn software_only_machine_can_start() {
        assert_eq!(
            select_adapter(vec![(true, "software")], Some),
            Some("software")
        );
    }

    #[test]
    fn no_compatible_device_is_reported_as_missing() {
        assert_eq!(
            select_adapter(vec![(false, 1), (true, 2)], |_| None::<u8>),
            None
        );
        assert_eq!(select_adapter(Vec::<(bool, u8)>::new(), Some), None);
    }

    #[test]
    fn basic_render_driver_is_software_even_without_flag() {
        assert!(is_software_adapter(false, 0x1414, 0x008c));
        assert!(is_software_adapter(true, 0, 0));
        assert!(!is_software_adapter(false, 0x1414, 0x008e));
        assert!(!is_software_adapter(false, 0x10de, 0x008c));
    }
}
