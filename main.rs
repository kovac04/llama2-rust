use std::fs;
use std::io;
use std::iter::Sum;

fn print_type_of<T>(_: &T) {
    println!("{}", std::any::type_name::<T>());
}


fn main() {
    let file_path: &str = "stories15M.bin";
    let data: Vec<u8> = fs::read(file_path).expect("Failed to read file");
    println!("{}", data[0]);
    println!("{}", data[1]);
    
}


// model data
struct ModelArgs {
    dim: usize,
    n_layers: usize,
    n_heads: usize, // query heads
    n_kv_heads: Option<i32>,
    vocab_size: Option<usize>,
    max_seq_len: usize,
    multiple_of : i16,
    ffn_dim_mult: f32,
    max_batch_size: i16,
    device: Option<String>,
}

impl Default for ModelArgs {
    fn default() -> Self {
        Self {
            dim:4096,
            n_layers: 32,
            n_heads: 32,
            n_kv_heads: None,
            vocab_size: None,
            max_seq_len: 2048,
            multiple_of : 256,
            ffn_dim_mult: 1e-5,
            max_batch_size: 32,
            device: None,
        }
    }
}
impl ModelArgs {
    pub fn validate(&self) {
        assert!(self.dim % self.n_heads == 0, "dim must be divisible by n_heads");
        assert!(self.vocab_size.is_some(), "Must have a vocab size");
    }
}
pub struct Transformer {
    args: ModelArgs,
    layers: Vec<EncoderBlock>,
}

impl Transformer {
    pub fn new(args: ModelArgs) -> Self {
        args.validate();
        let layers: Vec<EncoderBlock> =
            (0..args.n_layers)
            .map(|_| EncoderBlock::new(&args))
            .collect();





        Self {args, layers}


    }



    pub fn forward(&mut self, start_pos: i32) {
        
    }
}
pub struct RMSNorm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f32) -> Self{
        Self { weight: vec![1.0; dim], eps: eps}
    }

    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let size: usize = x.len();
        let mut sum_squares: f32 = 0.0;

        // for loop? best way to iterate? Maybe can use some map function to square and add each element in x[i]
        // for i in 0..size {
        //     sum_squares += x[i] * x[i] 
        // }
        sum_squares.iter().map(|v| v*v).sum(); // square
        sum_squares /= size as f32; // mean
        sum_squares += self.eps;
        sum_squares = 1.0 / sum_squares.sqrt(); // root... root mean square

        for i in 0..size {
            out[i] = self.weight[i] * (sum_squares * x[i])   // norm
        }
    }
}
struct EncoderBlock {
    args: ModelArgs,

}



impl EncoderBlock {
    pub fn new(args: &ModelArgs) -> Self {
        return Self { args: args };
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    let size: usize = x.len();
    let mut sum_squares: f32 = 0.0;

    // for loop? best way to iterate? Maybe can use some map function to square and add each element in x[j]
    for i in 0..size {
        sum_squares += x[i] * x[i] 
    }
    sum_squares /= size as f32;
    sum_squares += 1e-5;
    sum_squares = 1.0 / sum_squares.sqrt();

    for i in 0..size {
        out[i] = weight[i] * (sum_squares * x[i])
    }
}

fn matmul(out: &mut [f32], x: &[f32], w: &[f32], n: usize, d: usize) {
    for i in 0..d {
    let mut val: f32 = 0.0;
        for j in 0..n {
            val += w[i*n + j] * x[j];
        }
        out[i] = val;
    }
}