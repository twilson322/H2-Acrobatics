//! Reads the robot from its URDF file.

use crate::matrix::plus;
use crate::space::{Inertia, Mat3, Vec3, from_roll_pitch_yaw};

#[derive(Clone, Debug)]
pub struct Link {
    pub name: String,
    pub joint: String,
    /// The link before it, or nothing for the pelvis.
    pub parent: Option<usize>,
    pub offset: Vec3,
    pub turned: Mat3,
    pub axis: Vec3,
    pub lowest: f64,
    pub highest: f64,
    pub most_torque: f64,
    pub most_speed: f64,
    pub inertia: Inertia,
}

struct Tag<'a> {
    name: &'a str,
    text: &'a str,
}

impl<'a> Tag<'a> {
    fn attribute(&self, key: &str) -> Option<&'a str> {
        let start = self.text.find(&format!(" {key}=\""))? + key.len() + 3;
        self.text[start..].split('"').next()
    }

    fn number(&self, key: &str) -> f64 {
        self.attribute(key).and_then(|text| text.trim().parse().ok()).unwrap_or(0.0)
    }

    fn numbers(&self, key: &str) -> Vec3 {
        let mut out = [0.0; 3];
        for (value, text) in
            out.iter_mut().zip(self.attribute(key).unwrap_or("").split_whitespace())
        {
            *value = text.parse().unwrap_or(0.0);
        }
        out
    }
}

fn without_comments(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("<!--") {
        out.push_str(before);
        rest = after.split_once("-->").map_or("", |(_, after)| after);
    }
    out + rest
}

/// Everything between each `<name ...>` and its `</name>`, both included.
fn blocks<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let (open, close) = (format!("<{name} "), format!("</{name}>"));
    text.split(open.as_str())
        .skip(1)
        .filter_map(|part| part.split_once(close.as_str()).map(|(inside, _)| inside))
        .collect()
}

fn tag<'a>(block: &'a str, name: &'static str) -> Option<Tag<'a>> {
    let start = block.find(&format!("<{name} "))? + name.len() + 1;
    let end = start + block[start..].find('>')?;
    Some(Tag { name, text: &block[start..end] })
}

fn head(block: &str) -> Tag<'_> {
    let end = block.find('>').unwrap_or(block.len());
    // The leading space was cut off with the tag's name.
    Tag { name: "", text: &block[..end] }
}

fn own_name(block: &str) -> String {
    let text = head(block).text;
    text.split("name=\"").nth(1).and_then(|rest| rest.split('"').next()).unwrap_or("").to_string()
}

fn inertia_of(link: &str) -> Inertia {
    let Some((inertial, _)) =
        link.split_once("<inertial>").and_then(|(_, rest)| rest.split_once("</inertial>"))
    else {
        return Inertia::ZERO;
    };
    let entry = |name, key: &str| tag(inertial, name).map_or(0.0, |tag| tag.number(key));
    let [xx, xy, xz, yy, yz, zz] =
        ["ixx", "ixy", "ixz", "iyy", "iyz", "izz"].map(|key| entry("inertia", key));
    let about_center = crate::matrix::Matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]);
    let origin = tag(inertial, "origin");
    let numbers = |key: &str| origin.as_ref().map_or([0.0; 3], |tag| tag.numbers(key));
    let turned = from_roll_pitch_yaw(numbers("rpy"));
    Inertia::new(entry("mass", "value"), &[0.0; 3], &about_center).placed(&turned, &numbers("xyz"))
}

/// All links that a joint moves, each one after its parent. Links that are fixed to another become
/// part of it.
pub fn read(text: &str) -> Result<Vec<Link>, String> {
    let text = without_comments(text);
    let bodies = blocks(&text, "link");
    let joints = blocks(&text, "joint");
    let body = |name: &str| bodies.iter().find(|block| own_name(block) == name).copied();
    let inertia = |name: &str| body(name).map_or(Inertia::ZERO, inertia_of);

    let root = bodies.first().map(|block| own_name(block)).ok_or("the file has no links")?;
    let mut links = vec![Link {
        joint: String::new(),
        parent: None,
        offset: [0.0; 3],
        turned: Mat3::identity(),
        axis: [0.0; 3],
        lowest: 0.0,
        highest: 0.0,
        most_torque: 0.0,
        most_speed: 0.0,
        inertia: inertia(&root),
        name: root,
    }];
    // Where each link's own frame sits in the moving link that carries it.
    let mut placed = vec![(links[0].name.clone(), 0, Mat3::identity(), [0.0; 3])];
    let mut next = 0;
    while next < placed.len() {
        let (carrier_name, carrier, carrier_turned, carrier_offset) = placed[next].clone();
        next += 1;
        for joint in &joints {
            if tag(joint, "parent").and_then(|tag| tag.attribute("link")) != Some(&*carrier_name) {
                continue;
            }
            let child = tag(joint, "child").and_then(|tag| tag.attribute("link"));
            let child = child.ok_or("a joint has no child link")?.to_string();
            let origin = tag(joint, "origin");
            let numbers = |key: &str| origin.as_ref().map_or([0.0; 3], |tag| tag.numbers(key));
            let offset = plus(&carrier_turned.times(&numbers("xyz")), &carrier_offset);
            let turned = &carrier_turned * &from_roll_pitch_yaw(numbers("rpy"));
            if head(joint).text.contains("type=\"fixed\"") {
                let extra = inertia(&child).placed(&turned, &offset);
                links[carrier].inertia = links[carrier].inertia.plus(&extra);
                placed.push((child, carrier, turned, offset));
                continue;
            }
            let limit = tag(joint, "limit").ok_or("a moving joint has no limits")?;
            debug_assert_eq!(limit.name, "limit");
            links.push(Link {
                joint: own_name(joint),
                parent: Some(carrier),
                offset,
                turned,
                axis: tag(joint, "axis").ok_or("a moving joint has no axis")?.numbers("xyz"),
                lowest: limit.number("lower"),
                highest: limit.number("upper"),
                most_torque: limit.number("effort"),
                most_speed: limit.number("velocity"),
                inertia: inertia(&child),
                name: child.clone(),
            });
            placed.push((child, links.len() - 1, Mat3::identity(), [0.0; 3]));
        }
    }
    Ok(links)
}
