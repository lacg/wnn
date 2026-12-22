// CTRL-175 (ABI 116): the CTRL-110 MLP heads (ELU, LayerNorm, up to four hidden layers, an observation spec such as
// SimpleFlight's) in the MLP slot. Bit-for-bit twins of mlp_head.rs MlpHead::forward, mlp_obs.rs extras_into /
// assemble_into and ref_preview.rs. Compiled in ONLY under FC_MLPX(21), set for a population of such heads; the ReLU head
// on the feature vector keeps mlp_forward and its own pipeline. Words: mlp_gpu_spec.rs.
constant bool FC_MLPX [[function_constant(21)]];
constant bool MLPX = is_function_constant_defined(FC_MLPX) ? FC_MLPX : false;
#define MLPX_MAX_IN 256u // mlp_gpu_spec.rs MAX_OBS_IN
#define MLPX_MAX_WIDTH 1024u // mlp_head.rs MLP_GPU_MAX_WIDTH

// mlp_dense.rs DenseBlocks::forward: one dense layer, MLP_LANES neurons side by side, each its own ascending fma
// chain. p = blocks of [bias x 32 | w[.][0] x 32 | w[.][1] x 32 | ...]. Returns the layer's float count.
#define MLP_LANES 32u
inline uint mlp_dense(device const float *p, thread const float *x, uint ni, uint no, thread float *out)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	device const packed_float4 *w = (device const packed_float4 *)p;
	uint blocks = (no + MLP_LANES - 1u) / MLP_LANES;
	for (uint b = 0u; b < blocks; b++)
	{
		float4 a[8];
		for (uint k = 0u; k < 8u; k++)
			a[k] = float4(w[k]);
		w += 8;
		for (uint i = 0u; i < ni; i++)
		{
			float4 xi = float4(x[i]);
			for (uint k = 0u; k < 8u; k++)
				a[k] = fma(float4(w[k]), xi, a[k]);
			w += 8;
		}
		uint n = min(MLP_LANES, no - b * MLP_LANES);
		for (uint o = 0u; o < n; o++)
			out[b * MLP_LANES + o] = a[o / 4u][o % 4u];
	}
	return blocks * MLP_LANES * (ni + 1u);
}

// mlp_head.rs expm1_neg.
inline float mlpx_expm1_neg(float x)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	if (isnan(x))
		return x;
	if (x < -18.0f)
		return -1.0f;
	const float c[9] = {1.0f, 0.5f, 1.0f / 6.0f, 1.0f / 24.0f, 1.0f / 120.0f, 1.0f / 720.0f, 1.0f / 5040.0f, 1.0f / 40320.0f, 1.0f / 362880.0f};
	float n = round(x * 1.44269504088896340736f);
	float r = fma(-n, 1.4286068e-6f, fma(-n, 0.69314575f, x));
	float p = c[8];
	for (int i = 7; i >= 0; i--)
		p = fma(p, r, c[i]);
	p = p * r;
	int ni = int(n);
	if (ni == 0)
		return p;
	float two_n = as_type<float>(uint(ni + 127) << 23);
	return fma(two_n, p, two_n - 1.0f);
}

// mlp_head.rs layer_norm (LN_EPS = 1e-5).
inline void mlpx_layer_norm(thread float *v, uint n, device const float *gamma, device const float *beta)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float sum = 0.0f, sq = 0.0f;
	for (uint i = 0u; i < n; i++)
		sum += v[i];
	float mean = precise::divide(sum, float(n));
	for (uint i = 0u; i < n; i++)
	{
		float d = v[i] - mean;
		sq = fma(d, d, sq);
	}
	float inv = precise::divide(1.0f, precise::sqrt(precise::divide(sq, float(n)) + 1e-5f));
	for (uint i = 0u; i < n; i++)
		v[i] = fma((v[i] - mean) * inv, gamma[i], beta[i]);
}

// MlpHead::forward: blob = [shift | scale | per layer: DenseBlocks, (LayerNorm: gamma, beta)].
inline void mlpx_forward(thread const float *x, device const float *blob, uint n_in, uint n_out, constant uint *w, thread float *out)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float bufa[MLPX_MAX_WIDTH];
	float bufb[MLPX_MAX_WIDTH];
	for (uint i = 0u; i < n_in; i++)
		bufa[i] = (x[i] - blob[i]) * blob[n_in + i];
	device const float *p = blob + 2u * n_in;
	thread float *cur = bufa;
	thread float *nxt = bufb;
	uint ni = n_in;
	for (uint l = 0u; l <= w[0]; l++)
	{
		bool last = (l == w[0]);
		uint no = last ? n_out : w[1u + l];
		p += mlp_dense(p, cur, ni, no, nxt);
		for (uint o = 0u; o < no; o++)
		{
			float acc = nxt[o];
			if (last)
				out[o] = clamp(acc, 0.0f, 1.0f);
			else if (w[5] != 0u)
				nxt[o] = (acc > 0.0f) ? acc : mlpx_expm1_neg(acc);
			else
				nxt[o] = max(acc, 0.0f);
		}
		if (!last && w[6] != 0u)
		{
			mlpx_layer_norm(nxt, no, p, p + no);
			p += 2u * no;
		}
		ni = no;
		thread float *t = cur;
		cur = nxt;
		nxt = t;
	}
}

// ref_preview.rs rot_matrix: R (row-major, body -> world) of [w, x, y, z].
inline void mlpx_rot(float4 q, thread float *r)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w = q.x, x = q.y, y = q.z, z = q.w;
	float xx = x * x, yy = y * y, zz = z * z;
	float xy = x * y, xz = x * z, yz = y * z;
	float wx = w * x, wy = w * y, wz = w * z;
	r[0] = 1.0f - 2.0f * (yy + zz);
	r[1] = 2.0f * (xy - wz);
	r[2] = 2.0f * (xz + wy);
	r[3] = 2.0f * (xy + wz);
	r[4] = 1.0f - 2.0f * (xx + zz);
	r[5] = 2.0f * (yz - wx);
	r[6] = 2.0f * (xz - wy);
	r[7] = 2.0f * (yz + wx);
	r[8] = 1.0f - 2.0f * (xx + yy);
}

// This step's observation, as the student reads it.
struct MlpxObs
{
	float m[6];			// the MEASURED [x, y, z, vx, vy, vz]
	float z_ref;		// the altitude target
	float4 q;				// the student's attitude estimate (body -> world)
	float uprev[4]; // pwm − bank anchor
	float anchor;		// the commanded collective
	uint row;				// physical step
	uint base;			// the reference table's offset
	uint rows;			// its rows; 0 = hold (the origin)
};

// ref_preview.rs compute_into + apply_frame.
inline uint mlpx_preview(constant uint *w, thread const MlpxObs &o, device const float *tab, thread const float *r, thread float *x)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	for (uint j = 1u; j <= w[9]; j++)
	{
		float3 d = float3(-o.m[0], -o.m[1], o.z_ref - o.m[2]);
		if (o.rows != 0u)
		{
			uint rr = o.base + min(o.row + j * w[10], o.rows - 1u) * 6u;
			d.x = tab[rr] - o.m[0];
			d.y = tab[rr + 1u] - o.m[1];
		}
		for (uint c = 0u; c < 3u; c++)
			x[3u * (j - 1u) + c] = (w[11] != 0u) ? fma(r[c], d.x, fma(r[3u + c], d.y, r[6u + c] * d.z)) : d[c];
	}
	return 3u * w[9];
}

// mlp_obs.rs: the head input, block by block in spec order (block codes: mlp_gpu_spec.rs).
inline void mlpx_input(constant uint *w, thread const MlpxObs &o, thread const float *feats, uint n_feat, uint num_motors,
                       device const float *tab, thread float *x)
{
	float r[9];
	mlpx_rot(o.q, r);
	uint k = 0u;
	for (uint b = 0u; b < w[7]; b++)
	{
		uint code = (w[8] >> (4u * b)) & 15u;
		if (code == 0u)
			for (uint i = 0u; i < n_feat; i++)
				x[k++] = feats[i];
		else if (code == 1u)
			k += mlpx_preview(w, o, tab, r, x + k);
		else if (code == 2u)
			for (uint i = 0u; i < 3u; i++)
				x[k++] = o.m[3u + i];
		else if (code == 3u)
			for (uint i = 0u; i < 9u; i++)
				x[k++] = r[i];
		else if (code == 4u)
			for (uint i = 0u; i < num_motors; i++)
				x[k++] = o.uprev[i];
		else
			x[k++] = o.anchor;
	}
}

// CTRL-175 test kernel (ctrl175_head_tests.rs), not used by any scorer: one forward per thread on random inputs,
// then expm1 of the first input. dims = [n, n_in, n_out | the 16 head words].
kernel void controller_mlpx_forward(
		device const float *feats [[buffer(0)]],
		device const float *blob [[buffer(1)]],
		device float *outs [[buffer(2)]],
		constant uint *dims [[buffer(3)]],
		uint tid [[thread_position_in_grid]])
{
	if (tid >= dims[0])
		return;
	float x[MLPX_MAX_IN];
	for (uint i = 0u; i < dims[1]; i++)
		x[i] = feats[tid * dims[1] + i];
	float o[8];
	mlpx_forward(x, blob, dims[1], dims[2], dims + 3, o);
	for (uint k = 0u; k < dims[2]; k++)
		outs[tid * (dims[2] + 1u) + k] = o[k];
	outs[tid * (dims[2] + 1u) + dims[2]] = mlpx_expm1_neg(-fabs(x[0]));
}
