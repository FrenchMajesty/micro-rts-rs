//! Rust client for the headless bridge to the original Java MicroRTS engine.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub const OBSERVATION_PLANES: usize = 6;
pub const MASK_WIDTH: usize = 79;
pub type Order = [i32; 8];

#[derive(Debug, PartialEq, Eq)]
pub struct SeatView {
    /// Six raw planes, each stored in row-major order.
    pub planes: Vec<i32>,
    /// One source flag followed by 78 action factors per cell.
    pub mask: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Frame {
    pub tick: i32,
    pub terminal: bool,
    pub winner: Option<u8>,
    pub views: [SeatView; 2],
}

pub struct JavaMatch {
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
    cells: usize,
    started: bool,
    finished: bool,
}

impl JavaMatch {
    /// Start a configured GridNetBridge or RaiGridNetBridge command.
    pub fn spawn(mut command: Command, width: usize, height: usize) -> io::Result<Self> {
        if !(1..=64).contains(&width) || !(1..=64).contains(&height) {
            return Err(invalid_input("board dimensions must each be in 1..=64"));
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = BufWriter::new(child.stdin.take().expect("piped Java stdin"));
        let output = BufReader::new(child.stdout.take().expect("piped Java stdout"));
        Ok(Self {
            child,
            input,
            output,
            cells: width * height,
            started: false,
            finished: false,
        })
    }

    pub fn reset(&mut self) -> io::Result<Frame> {
        self.send(b"r")?;
        self.read_frame()
    }

    /// Submit sparse GridNet rows, with source cell first, for both players.
    pub fn step(&mut self, orders: [&[Order]; 2]) -> io::Result<Frame> {
        if !self.started || self.finished {
            return Err(invalid_input("reset the match before stepping"));
        }
        for seat in orders {
            if seat.len() > self.cells
                || seat
                    .iter()
                    .any(|row| !(0..self.cells as i32).contains(&row[0]))
            {
                return Err(invalid_input(
                    "order count or source cell is outside the board",
                ));
            }
        }
        let mut request = Vec::with_capacity(9 + (orders[0].len() + orders[1].len()) * 32);
        request.push(b's');
        for seat in orders {
            request.extend_from_slice(&(seat.len() as i32).to_be_bytes());
            for row in seat {
                for value in row {
                    request.extend_from_slice(&value.to_be_bytes());
                }
            }
        }
        self.send(&request)?;
        self.read_frame()
    }

    /// Read the upstream serialized game state and next unit ID for this tick.
    pub fn snapshot(&mut self) -> io::Result<Vec<u8>> {
        if !self.started {
            return Err(invalid_input("reset the match before reading its state"));
        }
        self.send(b"j")?;
        let mut length = [0; 4];
        self.output.read_exact(&mut length)?;
        let length = u32::from_be_bytes(length) as usize;
        if length > 4 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Java snapshot length",
            ));
        }
        let mut snapshot = vec![0; length];
        self.output.read_exact(&mut snapshot)?;
        Ok(snapshot)
    }

    fn send(&mut self, request: &[u8]) -> io::Result<()> {
        self.input.write_all(request)?;
        self.input.flush()
    }

    fn read_frame(&mut self) -> io::Result<Frame> {
        let mut header = [0; 6];
        self.output.read_exact(&mut header)?;
        let tick = i32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let terminal = header[4] != 0;
        let winner = match header[5] {
            0 | 1 => Some(header[5]),
            255 => None,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Java winner",
                ));
            }
        };
        let views = [self.read_view()?, self.read_view()?];
        self.started = true;
        self.finished = terminal;
        Ok(Frame {
            tick,
            terminal,
            winner,
            views,
        })
    }

    fn read_view(&mut self) -> io::Result<SeatView> {
        let mut bytes = vec![0; self.cells * OBSERVATION_PLANES * 4];
        self.output.read_exact(&mut bytes)?;
        let planes = bytes
            .chunks_exact(4)
            .map(|v| i32::from_be_bytes([v[0], v[1], v[2], v[3]]))
            .collect();
        let mut mask = vec![0; self.cells * MASK_WIDTH];
        self.output.read_exact(&mut mask)?;
        Ok(SeatView { planes, mask })
    }
}

impl Drop for JavaMatch {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
