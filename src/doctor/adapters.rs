//! Best-effort OS display inventory. These names do not identify CUDA ordinals.
pub(super) fn names() -> Vec<String> {
    let mut names = platform_names();
    names.sort_unstable();
    names.dedup();
    names
}

#[cfg(windows)]
fn platform_names() -> Vec<String> {
    // DISPLAY_DEVICEW from wingdi.h. Only the friendly display name is reported.
    #[repr(C)]
    struct DisplayDevice {
        size: u32,
        _name: [u16; 32],
        description: [u16; 128],
        _flags: u32,
        _id: [u16; 128],
        _key: [u16; 128],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        #[link_name = "EnumDisplayDevicesW"]
        fn enum_display_devices(
            parent: *const u16,
            index: u32,
            device: *mut DisplayDevice,
            flags: u32,
        ) -> i32;
    }

    let mut names = Vec::new();
    for index in 0.. {
        let mut display = DisplayDevice {
            size: std::mem::size_of::<DisplayDevice>() as u32,
            _name: [0; 32],
            description: [0; 128],
            _flags: 0,
            _id: [0; 128],
            _key: [0; 128],
        };
        // SAFETY: null requests adapters. The caller owns the writable structure
        // with the required byte size for the duration of this synchronous call.
        if unsafe { enum_display_devices(std::ptr::null(), index, &mut display, 0) } == 0 {
            break;
        }
        let end = display
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(display.description.len());
        let name = String::from_utf16_lossy(&display.description[..end]);
        if !name.trim().is_empty() {
            names.push(name.trim().to_owned());
        }
    }
    names
}

#[cfg(target_os = "linux")]
fn platform_names() -> Vec<String> {
    drm_names(std::path::Path::new("/sys/class/drm"))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn platform_names() -> Vec<String> {
    Vec::new()
}

#[cfg(any(target_os = "linux", test))]
fn drm_names(root: &std::path::Path) -> Vec<String> {
    use std::fs;
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            name.to_str()?.strip_prefix("card")?.parse::<u32>().ok()?;
            let device = entry.path().join("device");
            if let Ok(product) = fs::read_to_string(device.join("product_name")) {
                if !product.trim().is_empty() {
                    return Some(product.trim().to_owned());
                }
            }
            let number = |file: &str| {
                let s = fs::read_to_string(device.join(file)).ok()?;
                u16::from_str_radix(s.trim().strip_prefix("0x")?, 16).ok()
            };
            Some(format!(
                "PCI {:04x}:{:04x}",
                number("vendor")?,
                number("device")?
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn drm_reports_models_or_pci_ids_and_ignores_connectors() {
        use std::fs;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        assert!(super::drm_names(&root.join("missing")).is_empty());
        for name in ["card0", "card1", "card2", "card0-HDMI-A-1", "renderD128"] {
            let dir = root.join(name).join("device");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("vendor"), "0x10de\n").unwrap();
            if name != "card2" {
                fs::write(dir.join("device"), "0x0001\n").unwrap();
            }
        }
        fs::write(root.join("card1/device/product_name"), "Example GPU\n").unwrap();
        let mut names = super::drm_names(root);
        names.sort();
        assert_eq!(names, ["Example GPU", "PCI 10de:0001"]);
    }
}
