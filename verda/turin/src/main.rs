// SPDX-License-Identifier: Apache-2.0
//! Operator-only SEV-SNP verifier. No code or credentials from the rental host.
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};
use stogas_sev_snp::{
    Endorsements, GuestPolicyRule, PlatformRule, Policy, Product, REPORT_SIZE, Report, SigningKey,
    TcbVersion, kds, verify,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const FLOOR: u64 = 0x7600000008010101;

fn platform_policy(data: [u8; 64], floor: u64) -> Result<Policy> {
    if data == [0; 64]
        || floor
            .to_le_bytes()
            .iter()
            .zip(FLOOR.to_le_bytes())
            .any(|(a, b)| *a < b)
    {
        return Err("invalid verifier reference".into());
    }
    let tcb = TcbVersion::from_bytes(floor.to_le_bytes(), Product::Turin)?;
    Ok(Policy {
        report_data: Some(data),
        vmpl: Some(0),
        guest_policy: GuestPolicyRule {
            exact: Some(0x20000),
            ..Default::default()
        },
        signers: vec![SigningKey::Vcek],
        require_crl: true,
        platforms: vec![PlatformRule {
            product: Some(Product::Turin),
            cpuid_family: Some(0x1a),
            cpuid_model: Some(2),
            cpuid_stepping: Some(1),
            minimum_tcb: Some(tcb),
            minimum_launch_tcb: Some(tcb),
            permit_provisional_firmware: false,
            required_launch_mitigation_mask: 1 << 12,
            required_current_mitigation_mask: 1 << 12,
            ..Default::default()
        }],
        ..Default::default()
    })
}

fn policy(measurement: [u8; 48], data: [u8; 64], floor: u64) -> Result<Policy> {
    if measurement == [0; 48] {
        return Err("missing measurement".into());
    }
    let mut p = platform_policy(data, floor)?;
    p.measurements.push(measurement);
    p.validate()?;
    Ok(p)
}

fn vcek_path(raw: &[u8]) -> Result<String> {
    let r = Report::parse(raw)?;
    if r.product() != Some(Product::Turin)
        || r.cpuid() != Some([0x1a, 2, 1])
        || r.signing_key() != SigningKey::Vcek
    {
        return Err("expected Turin C1 VCEK".into());
    }
    Ok(kds::vcek_path(
        Product::Turin,
        r.chip_id(),
        r.reported_tcb(),
    )?)
}

// The library constructs both paths from typed fields. Never expose the chip ID
// in argv or logs, use a caller-provided origin, or follow redirects.
fn fetch(path: &str) -> Result<Vec<u8>> {
    let mut child = Command::new("/usr/bin/curl")
        .env_clear()
        .args([
            "-q",
            "--silent",
            "--fail",
            "--proto",
            "=https",
            "--connect-timeout",
            "5",
            "--max-time",
            "20",
            "--max-filesize",
            "1048576",
            "--config",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let sent = writeln!(
        child.stdin.take().unwrap(),
        "url = \"{}{path}\"",
        kds::ORIGIN
    );
    let out = child.wait_with_output()?;
    sent?;
    if !out.status.success() || !(1..=1048576).contains(&out.stdout.len()) {
        return Err("AMD collateral unavailable".into());
    }
    Ok(out.stdout)
}

fn collateral(path: &str) -> Result<(Vec<u8>, Vec<u8>)> {
    // Both requests are independent. Always join before returning, including on error.
    std::thread::scope(|scope| {
        let crl = scope.spawn(|| fetch(&kds::crl_path(Product::Turin)));
        let leaf = fetch(path);
        let crl = crl.join().map_err(|_| "AMD CRL lookup failed")?;
        Ok((leaf?, crl?))
    })
}

fn reference<const N: usize>(s: &str) -> Result<[u8; N]> {
    if s.len() != 2 * N || !s.is_ascii() {
        return Err("invalid reference size".into());
    }
    let mut value = [0; N];
    for (i, b) in value.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(value)
}

// Stock SSH diagnostics never authenticate a workload. There is no training
// receipt on this path, even on a host which meets the platform requirements.
fn stock(raw: &[u8], endorsements: &Endorsements, nonce: [u8; 64], now: u64) -> Result<()> {
    let diagnostic = Policy {
        report_data: Some(nonce),
        vmpl: Some(0),
        signers: vec![SigningKey::Vcek],
        require_crl: true,
        ..Default::default()
    };
    let verified = verify(raw, endorsements, &diagnostic, now)?;
    if !verified.revocation_checked() || verified.product() != Product::Turin {
        return Err("stock endorsement rejected".into());
    }
    let platform = platform_policy(nonce, FLOOR)?;
    if platform.check(&verified).is_err() {
        println!("stock:authenticated:ineligible");
        return Err("stock platform rejected".into());
    }
    println!("stock:authenticated:compatible");
    Ok(())
}

fn main() -> Result<()> {
    enum Mode {
        Stock([u8; 64]),
        Workload(Box<Policy>),
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    let pins = match args.as_slice() {
        [mode, nonce] if mode == "--stock" => Mode::Stock(reference(nonce)?),
        [measurement, data, floor] => Mode::Workload(Box::new(policy(
            reference(measurement)?,
            reference(data)?,
            floor.parse()?,
        )?)),
        _ => return Err("expected launch SHA384, report data and TCB floor".into()),
    };
    let mut raw = Vec::new();
    io::stdin()
        .take(REPORT_SIZE as u64 + 1)
        .read_to_end(&mut raw)?;
    let path = vcek_path(&raw)?;
    let (leaf, crl) = collateral(&path)?;
    let endorsements = Endorsements {
        leaf: &leaf,
        intermediate: None,
        crl: Some(&crl),
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let pins = match pins {
        Mode::Workload(p) => p,
        Mode::Stock(nonce) => return stock(&raw, &endorsements, nonce, now),
    };
    let verified = verify(&raw, &endorsements, &pins, now)?;
    if !verified.revocation_checked() {
        return Err("missing revocation status".into());
    }
    println!("mindseed-turin-v1:verified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turin_kds() {
        let mut chip = [0u8; 64];
        chip[..8].copy_from_slice(&[0xab; 8]);
        let tcb =
            TcbVersion::from_bytes(0x6100000005020301u64.to_le_bytes(), Product::Turin).unwrap();
        assert_eq!(
            kds::vcek_path(Product::Turin, &chip, tcb).unwrap(),
            "/vcek/v1/Turin/abababababababab?fmcSPL=1&blSPL=3&teeSPL=2&snpSPL=5&ucodeSPL=97"
        );
        assert!(kds::vcek_path(Product::Turin, &[0; 64], tcb).is_err());
        assert!(policy([1; 48], [2; 64], 0x7700000005010101).is_err());
        assert!(vcek_path(&[0; REPORT_SIZE]).is_err());
    }

    // Historical signed Oak evidence, checked at a date inside the fixture CRL.
    // Neither the test time nor the fixture policy exists in the release binary.
    #[test]
    fn signed_turin() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local/turin");
        let mut raw = std::fs::read(root.join("turin-report.bin"))?;
        let mut leaf = std::fs::read(root.join("turin-vcek.der"))?;
        let mut crl = std::fs::read(root.join("turin.crl"))?;
        let when = 1_794_614_400;
        assert!(vcek_path(&raw)?.ends_with("?fmcSPL=0&blSPL=1&teeSPL=0&snpSPL=2&ucodeSPL=71"));
        let production = policy(
            raw[0x90..0xc0].try_into()?,
            raw[0x50..0x90].try_into()?,
            FLOOR,
        )?;
        production.validate()?;
        let e = Endorsements {
            leaf: &leaf,
            intermediate: None,
            crl: Some(&crl),
        };
        let reason = stock(&raw, &e, raw[0x50..0x90].try_into()?, when).unwrap_err();
        assert_eq!(reason.to_string(), "stock platform rejected");
        assert!(stock(&raw, &e, [3; 64], when).is_err());
        let mut fixture = production.clone();
        fixture.guest_policy.exact = Some(0x30000);
        let p = &mut fixture.platforms[0];
        p.minimum_tcb = None;
        p.minimum_launch_tcb = None;
        p.required_current_mitigation_mask = 0;
        p.required_launch_mitigation_mask = 0;
        let check = |raw: &[u8], leaf: &[u8], crl: Option<&[u8]>, policy: &Policy, now| {
            verify(
                raw,
                &Endorsements {
                    leaf,
                    intermediate: None,
                    crl,
                },
                policy,
                now,
            )
        };
        assert!(check(&raw, &leaf, Some(&crl), &fixture, when)?.revocation_checked());
        if std::env::var("MINDSEED_TEST_LIVE_KDS").as_deref() == Ok("1") {
            let (current_leaf, current_crl) = collateral(&vcek_path(&raw)?)?;
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
            let live = check(&raw, &current_leaf, Some(&current_crl), &fixture, now)?;
            assert!(live.revocation_checked());
            assert!(production.check(&live).is_err());
        }
        assert!(check(&raw, &leaf, Some(&crl), &production, when).is_err());
        assert!(check(&raw, &leaf, None, &fixture, when).is_err());
        assert!(check(&raw, &leaf, Some(&crl), &fixture, 0).is_err());
        let mut wrong = fixture.clone();
        wrong.report_data = Some([3; 64]);
        assert!(check(&raw, &leaf, Some(&crl), &wrong, when).is_err());
        wrong = fixture.clone();
        wrong.measurements = vec![[4; 48]];
        assert!(check(&raw, &leaf, Some(&crl), &wrong, when).is_err());
        raw[0x2a0] ^= 1;
        assert!(check(&raw, &leaf, Some(&crl), &fixture, when).is_err());
        raw[0x2a0] ^= 1;
        leaf[100] ^= 1;
        assert!(check(&raw, &leaf, Some(&crl), &fixture, when).is_err());
        leaf[100] ^= 1;
        crl[100] ^= 1;
        assert!(check(&raw, &leaf, Some(&crl), &fixture, when).is_err());
        Ok(())
    }
}
