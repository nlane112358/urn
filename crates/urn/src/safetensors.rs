// crates/urn/src/safetensors.rs
//! Minimal, zero-dependency `no_std` + `alloc` SafeTensors parser.

use alloc::string::String;
use alloc::vec::Vec;

const MAX_HEADER_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Other(String),
}

impl Dtype {
    fn from_name(name: &str) -> Self {
        match name {
            "F32" => Self::F32,
            other => Self::Other(String::from(other)),
        }
    }

    fn known_byte_size(&self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::Other(s) => match s.as_str() {
                "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => Some(1),
                "I16" | "U16" | "F16" | "BF16" => Some(2),
                "I32" | "U32" => Some(4),
                "F64" | "I64" | "U64" => Some(8),
                _ => None,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafeTensorError {
    HeaderTooSmall,
    HeaderTooLarge,
    InvalidHeaderUtf8,
    InvalidHeader,
    InvalidOffset,
    TensorNotFound(String),
}

#[derive(Debug, Clone)]
struct TensorInfo {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    dtype: &'a Dtype,
    shape: &'a [usize],
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn dtype(&self) -> &Dtype {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensors<'a> {
    tensors: Vec<TensorInfo>,
    data: &'a [u8],
}

impl<'a> SafeTensors<'a> {
    pub fn deserialize(bytes: &'a [u8]) -> Result<Self, SafeTensorError> {
        if bytes.len() < 8 {
            return Err(SafeTensorError::HeaderTooSmall);
        }
        let header_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let header_len =
            usize::try_from(header_len_u64).map_err(|_| SafeTensorError::HeaderTooLarge)?;
        let body = &bytes[8..];
        if header_len > body.len() {
            return Err(SafeTensorError::HeaderTooLarge);
        }
        let header_bytes = &body[..header_len];
        let data = &body[header_len..];
        let header_str =
            core::str::from_utf8(header_bytes).map_err(|_| SafeTensorError::InvalidHeaderUtf8)?;

        let mut parser = JsonParser::new(header_str);
        let tensors = parser.parse_header(data.len())?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(SafeTensorError::InvalidHeader);
        }
        Ok(Self { tensors, data })
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>, SafeTensorError> {
        let info = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| SafeTensorError::TensorNotFound(String::from(name)))?;
        Ok(TensorView {
            dtype: &info.dtype,
            shape: &info.shape,
            data: &self.data[info.begin..info.end],
        })
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, ch: u8) -> Result<(), SafeTensorError> {
        self.skip_ws();
        if self.next() == Some(ch) {
            Ok(())
        } else {
            Err(SafeTensorError::InvalidHeader)
        }
    }

    fn parse_header(&mut self, data_len: usize) -> Result<Vec<TensorInfo>, SafeTensorError> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut tensors = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(tensors);
        }
        loop {
            let key = self.parse_string()?;
            self.expect(b':')?;
            if key == "__metadata__" {
                self.skip_metadata()?;
            } else {
                if tensors.iter().any(|t: &TensorInfo| t.name == key) {
                    return Err(SafeTensorError::InvalidHeader);
                }
                let info = self.parse_tensor_info(key, data_len)?;
                tensors.push(info);
            }
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(SafeTensorError::InvalidHeader),
            }
        }
        Ok(tensors)
    }

    fn skip_metadata(&mut self) -> Result<(), SafeTensorError> {
        self.skip_ws();
        self.expect(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let _key = self.parse_string()?;
            self.expect(b':')?;
            self.skip_value(1)?;
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(SafeTensorError::InvalidHeader),
            }
        }
        Ok(())
    }

    fn parse_tensor_info(
        &mut self,
        name: String,
        data_len: usize,
    ) -> Result<TensorInfo, SafeTensorError> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut dtype: Option<Dtype> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<(usize, usize)> = None;

        if self.peek() == Some(b'}') {
            return Err(SafeTensorError::InvalidHeader);
        }
        loop {
            let field = self.parse_string()?;
            self.expect(b':')?;
            match field.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err(SafeTensorError::InvalidHeader);
                    }
                    let raw = self.parse_string()?;
                    dtype = Some(Dtype::from_name(&raw));
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(SafeTensorError::InvalidHeader);
                    }
                    shape = Some(self.parse_usize_array()?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(SafeTensorError::InvalidHeader);
                    }
                    let pair = self.parse_usize_array()?;
                    if pair.len() != 2 {
                        return Err(SafeTensorError::InvalidHeader);
                    }
                    offsets = Some((pair[0], pair[1]));
                }
                _ => return Err(SafeTensorError::InvalidHeader),
            }
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(SafeTensorError::InvalidHeader),
            }
        }

        let dtype = dtype.ok_or(SafeTensorError::InvalidHeader)?;
        let shape = shape.ok_or(SafeTensorError::InvalidHeader)?;
        let (begin, end) = offsets.ok_or(SafeTensorError::InvalidHeader)?;

        if begin > end || end > data_len {
            return Err(SafeTensorError::InvalidOffset);
        }
        if let Some(elem_size) = dtype.known_byte_size() {
            let elem_count = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(SafeTensorError::InvalidOffset)?;
            let expected_bytes = elem_count
                .checked_mul(elem_size)
                .ok_or(SafeTensorError::InvalidOffset)?;
            if end - begin != expected_bytes {
                return Err(SafeTensorError::InvalidOffset);
            }
        }

        Ok(TensorInfo {
            name,
            dtype,
            shape,
            begin,
            end,
        })
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>, SafeTensorError> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(SafeTensorError::InvalidHeader),
            }
        }
        Ok(out)
    }

    fn parse_usize(&mut self) -> Result<usize, SafeTensorError> {
        self.skip_ws();
        let first = self.next().ok_or(SafeTensorError::InvalidHeader)?;
        if !first.is_ascii_digit() {
            return Err(SafeTensorError::InvalidHeader);
        }
        if first == b'0' {
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SafeTensorError::InvalidHeader);
            }
            return Ok(0);
        }
        let mut val = (first - b'0') as usize;
        while let Some(b @ b'0'..=b'9') = self.peek() {
            self.pos += 1;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as usize))
                .ok_or(SafeTensorError::InvalidOffset)?;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, SafeTensorError> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'"' {
                let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                    .map_err(|_| SafeTensorError::InvalidHeaderUtf8)?;
                out.push_str(s);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                    .map_err(|_| SafeTensorError::InvalidHeaderUtf8)?;
                out.push_str(s);
                self.pos += 1;
                let esc = self.next().ok_or(SafeTensorError::InvalidHeader)?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err(SafeTensorError::InvalidHeader);
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(SafeTensorError::InvalidHeader);
                            }
                            let scalar = 0x10000
                                + (((code as u32) - 0xD800) << 10)
                                + ((low as u32) - 0xDC00);
                            let ch =
                                char::from_u32(scalar).ok_or(SafeTensorError::InvalidHeader)?;
                            out.push(ch);
                        } else {
                            let ch =
                                char::from_u32(code as u32).ok_or(SafeTensorError::InvalidHeader)?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(SafeTensorError::InvalidHeader),
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err(SafeTensorError::InvalidHeader);
            }
            self.pos += 1;
        }
        Err(SafeTensorError::InvalidHeader)
    }

    fn parse_hex4(&mut self) -> Result<u16, SafeTensorError> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.next().ok_or(SafeTensorError::InvalidHeader)?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(SafeTensorError::InvalidHeader),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), SafeTensorError> {
        if depth > MAX_HEADER_DEPTH {
            return Err(SafeTensorError::InvalidHeader);
        }
        self.skip_ws();
        match self.peek().ok_or(SafeTensorError::InvalidHeader)? {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(()),
                        _ => return Err(SafeTensorError::InvalidHeader),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(()),
                        _ => return Err(SafeTensorError::InvalidHeader),
                    }
                }
            }
            b't' => self.expect_literal(b"true"),
            b'f' => self.expect_literal(b"false"),
            b'n' => self.expect_literal(b"null"),
            b'-' | b'0'..=b'9' => self.skip_number(),
            _ => Err(SafeTensorError::InvalidHeader),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), SafeTensorError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(SafeTensorError::InvalidHeader)
        }
    }

    fn skip_number(&mut self) -> Result<(), SafeTensorError> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.next().ok_or(SafeTensorError::InvalidHeader)? {
            b'0' => {}
            b'1'..=b'9' => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(SafeTensorError::InvalidHeader),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.next(), Some(b'0'..=b'9')) {
                return Err(SafeTensorError::InvalidHeader);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.next(), Some(b'0'..=b'9')) {
                return Err(SafeTensorError::InvalidHeader);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }
}
