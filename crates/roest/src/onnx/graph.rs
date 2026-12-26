use std::collections::HashSet;

use super::recognize::Fingerprint;
#[cfg(test)]
use crate::fnv1a;
use crate::onnx::interface::ValueInfo;
use crate::onnx::tensor::Tensor;
use crate::onnx::wire::Fields;
use crate::onnx::{Budget, Data, Result, error};

/// How deep graphs may be nested. Real files have a handful of levels.
const MAX_DEPTH: usize = 32;

/// A whole file.
#[derive(Clone, Debug, PartialEq)]
pub struct Model<'a> {
    file: &'a [u8],
    /// The versions of the operator sets that the nodes use.
    /// Declared operator sets for consumers that interpret the graph.
    pub opsets: Vec<Opset<'a>>,
    pub graph: Graph<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opset<'a> {
    /// Empty for ONNX's own operators.
    /// Operator namespace. The empty domain denotes standard ONNX operators.
    pub domain: &'a str,
    pub version: i64,
}

/// Nodes that compute values from each other. A graph inside an attribute can also use the values of
/// the graphs around it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph<'a> {
    /// In an order they can be computed in.
    pub nodes: Vec<Node<'a>>,
    /// Constants, under their own names.
    pub initializers: Vec<Tensor<'a>>,
    /// Older files list the initializers here too.
    pub inputs: Vec<ValueInfo<'a>>,
    pub outputs: Vec<ValueInfo<'a>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node<'a> {
    pub op: &'a str,
    /// Empty for ONNX's own operators.
    /// Operator namespace. The empty domain denotes standard ONNX operators.
    pub domain: &'a str,
    pub name: &'a str,
    /// Names of values. An empty one stands for an optional input that is left out.
    pub inputs: Vec<&'a str>,
    pub outputs: Vec<&'a str>,
    pub attributes: Vec<Attribute<'a>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attribute<'a> {
    pub name: &'a str,
    pub value: Value<'a>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value<'a> {
    Float(f32),
    Int(i64),
    String(&'a [u8]),
    Tensor(Tensor<'a>),
    Graph(Graph<'a>),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<&'a [u8]>),
    /// A type that is not read here, by ONNX's number for it.
    Unsupported(i64),
}

impl<'a> Model<'a> {
    /// Reads the bytes of an ONNX file.
    pub fn read(file: &'a [u8]) -> Result<Self> {
        Self::decode(file, &mut Budget::new(file))
    }

    fn decode(file: &'a [u8], budget: &mut Budget) -> Result<Self> {
        if file.len() > super::MAX_BYTES {
            return error("ONNX file exceeds 16 MiB");
        }
        let mut opsets = Vec::new();
        let mut graph = None;
        let mut fields = Fields::of(file);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    7 => {
                        if graph
                            .replace(Graph::read(field.bytes()?, 0, budget)?)
                            .is_some()
                        {
                            return error("the file has two main graphs");
                        }
                    }
                    8 => budget.push(&mut opsets, Opset::read(field.bytes()?)?)?,
                    _ => {}
                }
                Ok(())
            })?;
        }
        match graph {
            Some(graph) => Ok(Self {
                file,
                opsets,
                graph,
            }),
            None => error("this is not an ONNX file, or it has no graph"),
        }
    }
}

impl Model<'_> {
    /// Hashes the original file with the selected raw tensor payloads replaced by zeros.
    /// Packed and unpacked float lists and all protobuf framing remain in the hash.
    pub fn fingerprint(
        &self,
        nested: bool,
        mut blank: impl FnMut(&str, &Tensor<'_>) -> bool,
    ) -> Result<Fingerprint> {
        let graphs = if nested {
            self.graph.all()
        } else {
            vec![&self.graph]
        };
        let mut ranges = Vec::new();
        for (name, tensor) in graphs.into_iter().flat_map(Graph::tensors) {
            if let Data::Raw(raw) = tensor.data
                && blank(name, tensor)
                && !raw.is_empty()
            {
                let range = raw
                    .as_ptr()
                    .addr()
                    .checked_sub(self.file.as_ptr().addr())
                    .and_then(|start| start.checked_add(raw.len()).map(|end| start..end));
                let Some(range) = range.filter(|r| r.end <= self.file.len()) else {
                    let name = crate::diagnostic::name(name);
                    return error(format!("tensor {name} is outside the model file"));
                };
                if ranges.try_reserve(1).is_err() {
                    return error("cannot allocate ONNX fingerprint ranges");
                }
                ranges.push(range);
            }
        }
        // Graph traversal need not follow file order. The payloads are
        // disjoint protobuf fields, so feed each gap and zero run once.
        ranges.sort_unstable_by_key(|r| r.start);
        let mut start = 0;
        let mut hash = crate::digest::FNV_OFFSET;
        for range in ranges {
            hash = crate::digest::extend(hash, self.file[start..range.start].iter().copied());
            hash = crate::digest::extend(hash, std::iter::repeat_n(0, range.len()));
            start = range.end;
        }
        Ok(Fingerprint(crate::digest::extend(
            hash,
            self.file[start..].iter().copied(),
        )))
    }
}

impl<'a> Opset<'a> {
    fn read(message: &'a [u8]) -> Result<Self> {
        let (mut domain, mut version) = ("", 0);
        let mut fields = Fields::of(message);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    1 => domain = field.text()?,
                    2 => version = field.int()?,
                    _ => {}
                }
                Ok(())
            })?;
        }
        Ok(Self { domain, version })
    }
}

impl<'a> Graph<'a> {
    fn read(message: &'a [u8], depth: usize, budget: &mut Budget) -> Result<Self> {
        if depth == MAX_DEPTH {
            return error("the graphs in the file are nested too deep");
        }
        let mut graph = Self::default();
        let mut fields = Fields::of(message);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    1 => {
                        let node = Node::read(field.bytes()?, depth, budget)?;
                        budget.push(&mut graph.nodes, node)?;
                    }
                    5 => {
                        let tensor = Tensor::decode(field.bytes()?, budget)?;
                        budget.push(&mut graph.initializers, tensor)?;
                    }
                    11 | 12 => {
                        let info = ValueInfo::read(field.bytes()?, budget)?;
                        let list = if number == 11 {
                            &mut graph.inputs
                        } else {
                            &mut graph.outputs
                        };
                        budget.push(list, info)?;
                    }
                    _ => {}
                }
                Ok(())
            })?;
        }
        let mut seen = HashSet::new();
        let computed = graph.nodes.iter().flat_map(|node| &node.outputs).copied();
        let constant = graph.initializers.iter().map(|tensor| tensor.name);
        for name in computed.chain(constant).filter(|name| !name.is_empty()) {
            if seen.try_reserve(1).is_err() {
                return error("cannot allocate ONNX name index");
            }
            if !seen.insert(name) {
                let name = crate::diagnostic::name(name);
                return error(format!("the value {name} is defined twice in one graph"));
            }
        }
        Ok(graph)
    }

    /// The constants of this graph, not of those inside it, with the names its nodes use for them.
    pub fn tensors(&self) -> impl Iterator<Item = (&'a str, &Tensor<'a>)> {
        let initializers = self.initializers.iter().map(|tensor| (tensor.name, tensor));
        let constants = self.nodes.iter().filter_map(Node::constant);
        initializers.chain(constants)
    }

    /// The constant with this name in this graph.
    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensors()
            .find_map(|(found, tensor)| (found == name).then_some(tensor))
    }

    /// This graph and every one inside it.
    pub fn all(&self) -> Vec<&Self> {
        let mut graphs = vec![self];
        let mut next = 0;
        while let Some(&graph) = graphs.get(next) {
            let attributes = graph.nodes.iter().flat_map(|node| &node.attributes);
            graphs.extend(attributes.filter_map(|attribute| match &attribute.value {
                Value::Graph(inner) => Some(inner),
                _ => None,
            }));
            next += 1;
        }
        graphs
    }
}

impl<'a> Node<'a> {
    fn read(message: &'a [u8], depth: usize, budget: &mut Budget) -> Result<Self> {
        let mut node = Self::default();
        let mut fields = Fields::of(message);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    1 => budget.push(&mut node.inputs, field.text()?)?,
                    2 => budget.push(&mut node.outputs, field.text()?)?,
                    3 => node.name = field.text()?,
                    4 => node.op = field.text()?,
                    5 => {
                        let attr = Attribute::read(field.bytes()?, depth, budget)?;
                        budget.push(&mut node.attributes, attr)?;
                    }
                    7 => node.domain = field.text()?,
                    _ => {}
                }
                Ok(())
            })?;
        }
        Ok(node)
    }

    pub fn attribute(&self, name: &str) -> Option<&Value<'a>> {
        self.attributes
            .iter()
            .find_map(|attribute| (attribute.name == name).then_some(&attribute.value))
    }

    /// The tensor of a `Constant` node, with the name other nodes use for it.
    fn constant(&self) -> Option<(&'a str, &Tensor<'a>)> {
        match (self.op, self.attribute("value"), &self.outputs[..]) {
            ("Constant", Some(Value::Tensor(tensor)), &[output]) => Some((output, tensor)),
            _ => None,
        }
    }
}

impl<'a> Attribute<'a> {
    fn read(message: &'a [u8], depth: usize, budget: &mut Budget) -> Result<Self> {
        let (mut name, mut kind) = ("", 0);
        let (mut float, mut int, mut string) = (0.0, 0, &[][..]);
        let (mut tensor, mut graph) = (None, None);
        let (mut floats, mut ints, mut strings) = (Vec::new(), Vec::new(), Vec::new());
        let mut fields = Fields::of(message);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    1 => name = field.text()?,
                    2 => float = field.float()?,
                    3 => int = field.int()?,
                    4 => string = field.bytes()?,
                    5 => tensor = Some(Tensor::decode(field.bytes()?, budget)?),
                    6 => graph = Some(Graph::read(field.bytes()?, depth + 1, budget)?),
                    7 => field.floats(&mut floats, budget)?,
                    8 => field.ints(&mut ints, budget)?,
                    9 => budget.push(&mut strings, field.bytes()?)?,
                    20 => kind = field.int()?,
                    _ => {}
                }
                Ok(())
            })?;
        }
        let value = match (kind, tensor, graph) {
            (1, _, _) => Value::Float(float),
            (2, _, _) => Value::Int(int),
            (3, _, _) => Value::String(string),
            (4, Some(tensor), _) => Value::Tensor(tensor),
            (5, _, Some(graph)) => Value::Graph(graph),
            (4 | 5, _, _) => {
                let name = crate::diagnostic::name(name);
                return error(format!("the attribute {name} has no value"));
            }
            (6, _, _) => Value::Floats(floats),
            (7, _, _) => Value::Ints(ints),
            (8, _, _) => Value::Strings(strings),
            (other, _, _) => Value::Unsupported(other),
        };
        Ok(Self { name, value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(number: u8, content: &[u8]) -> Vec<u8> {
        let mut bytes = vec![number << 3 | 2];
        let mut len = content.len();
        while len > 127 {
            bytes.push(u8::try_from(len % 128).expect("small") | 0x80);
            len /= 128;
        }
        bytes.push(u8::try_from(len).expect("small"));
        bytes.extend(content);
        bytes
    }

    #[test]
    fn unknown_fields_are_skipped_only_with_legal_numbers() {
        let mut file = field(7, &[0xf8, 0xff, 0xff, 0xff, 0x0f, 0]);
        assert!(Model::read(&file).is_ok());
        file.extend([0, 0]);
        let error = Model::read(&file).expect_err("zero after graph");
        assert_eq!(error.offset, Some(8));
        assert_eq!(error.field_path, [0]);

        let file = field(7, &field(1, &[0, 0]));
        let error = Model::read(&file).expect_err("zero inside node");
        assert_eq!(error.offset, Some(4));
        assert_eq!(error.field_path, [7, 1, 0]);
    }

    #[test]
    fn nested_field_error_has_file_offset_and_path() {
        let file = field(7, &field(1, &field(4, &[0xff])));
        let error = Model::read(&file).expect_err("invalid node operator name");
        assert_eq!(error.offset, Some(4));
        assert_eq!(error.field_path, [7, 1, 4]);
    }

    fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
        let mut message = Vec::new();
        message.extend(inputs.iter().flat_map(|name| field(1, name.as_bytes())));
        message.extend(outputs.iter().flat_map(|name| field(2, name.as_bytes())));
        message.extend(field(4, op.as_bytes()));
        message.extend(attributes.iter().flat_map(|a| field(5, a)));
        field(1, &message)
    }

    fn attribute(name: &str, kind: u8, value: &[u8]) -> Vec<u8> {
        [&field(1, name.as_bytes()), value, &[0xa0, 0x01, kind]].concat()
    }

    /// The whole number 2 as a tensor.
    fn two(name: &str) -> Vec<u8> {
        [&field(8, name.as_bytes())[..], &[0x10, 7, 0x38, 2]].concat()
    }

    #[test]
    fn a_graph_is_read_with_the_graphs_inside_it() {
        let constant = attribute("value", 4, &field(5, &two("")));
        let inner = [
            node("Constant", &[], &["weight"], &[constant]),
            node("Identity", &["weight"], &["y"], &[]),
            field(12, &field(1, b"y")),
        ]
        .concat();
        let branch = attribute("then_branch", 5, &field(6, &inner));
        let axes = attribute("axes", 7, &[0x40, 3, 0x40, 4]);
        let outer = [
            node("Clip", &["x", "", "weight"], &["c"], &[axes]),
            node("If", &["c"], &["y"], &[branch]),
            field(5, &two("weight")),
            field(11, &field(1, b"x")),
            field(12, &field(1, b"y")),
        ]
        .concat();
        let file = [field(8, &[0x10, 16]), field(7, &outer)].concat();
        let model = Model::read(&file).expect("a model");

        let opset = Opset {
            domain: "",
            version: 16,
        };
        assert_eq!(model.opsets, [opset]);
        let graphs = model.graph.all();
        assert_eq!(graphs.len(), 2);
        assert_eq!(graphs[0].inputs[0].name, "x");
        assert_eq!(graphs[0].outputs[0].name, "y");
        let clip = &model.graph.nodes[0];
        assert_eq!(clip.inputs, ["x", "", "weight"]);
        assert_eq!(clip.attribute("axes"), Some(&Value::Ints(vec![3, 4])));
        assert_eq!(clip.attribute("axis"), None);
        // Both graphs have a constant of this name, stored in different ways.
        for graph in graphs {
            let tensor = graph.tensor("weight").expect("a constant");
            assert_eq!(tensor.ints("weight"), Ok(vec![2]));
        }
    }

    #[test]
    fn fingerprint_uses_the_original_file() {
        let file = field(7, &field(5, &[0x10, 1, 0x4a, 4, 1, 2, 3, 4]));
        let mut model = Model::read(&file).expect("a model");
        let mut blank = file.clone();
        let len = blank.len();
        blank[len - 4..].fill(0);

        assert_eq!(
            model.fingerprint(false, |_, _| true),
            Ok(Fingerprint(fnv1a(blank)))
        );
        assert_eq!(
            model.fingerprint(false, |_, _| false),
            Ok(Fingerprint(fnv1a(file.iter().copied())))
        );

        let other = file.clone();
        model.graph = Model::read(&other).expect("a model").graph;
        assert!(model.fingerprint(false, |_, _| true).is_err());
    }

    #[test]
    fn fingerprint_handles_constants_before_initializers() {
        let raw = [0x10, 1, 0x4a, 1, 0xfe];
        let attr = attribute("value", 4, &field(5, &raw));
        let graph = [node("Constant", &[], &["x"], &[attr]), field(5, &raw)].concat();
        let file = field(7, &graph);
        let model = Model::read(&file).expect("two tensors");
        let blank = file.iter().map(|&b| if b == 0xfe { 0 } else { b });
        assert_eq!(
            model.fingerprint(false, |_, _| true),
            Ok(Fingerprint(fnv1a(blank)))
        );
    }

    #[test]
    fn a_name_with_two_values_is_an_error() {
        let graph = [field(5, &two("w")), node("Relu", &["x"], &["w"], &[])].concat();
        let error = Model::read(&field(7, &graph)).expect_err("ambiguous");
        assert!(error.message.contains("twice"), "{error}");
    }

    #[test]
    fn other_files_are_refused() {
        let wav = b"RIFF\x24\x00\x00\x00WAVEfmt ";
        for file in [&b""[..], wav, b"<!DOCTYPE html>", &field(1, b"pytorch")] {
            assert!(Model::read(file).is_err());
        }
        let twice = [field(7, &[]), field(7, &[])].concat();
        assert!(Model::read(&twice).is_err());
    }

    #[test]
    fn tensor_errors_keep_the_graph_name_and_file_offset() {
        let file = field(7, &field(5, &[0x10, 1, 0x4a, 1, 0]));
        let model = Model::read(&file).expect("graph");
        let tensor = &model.graph.initializers[0];
        let error = tensor.floats("bad\nname").expect_err("partial float");
        assert_eq!(error.offset, Some(4));
        assert!(error.message.contains("bad\\nname"));
    }

    #[test]
    fn tiny_fields_share_one_graph_budget() {
        let file = field(7, &[0x0a, 0, 0x0a, 0]);
        let mut budget = Budget::new(&file);
        budget.left = size_of::<Node<'_>>();
        let error = Model::decode(&file, &mut budget).expect_err("second node");
        assert_eq!(error.offset, Some(4));
        assert_eq!(error.field_path, [7, 1]);
        assert!(error.message.contains("budget"));
    }

    #[test]
    fn endless_nesting_is_refused() {
        let mut graph = Vec::new();
        for _ in 0..MAX_DEPTH {
            graph = node("If", &[], &[], &[attribute("g", 5, &field(6, &graph))]);
        }
        assert!(Model::read(&field(7, &graph)).is_err());
    }
}
