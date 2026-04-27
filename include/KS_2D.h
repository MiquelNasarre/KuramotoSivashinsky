#pragma once
#include "complex.h"

class Fourier2D
{
	friend class KS_GUI;
private:
	complex* values = nullptr;

	int mx = 0;
	int N = 0;
	double Lx = 1.0;
	double Ly = 1.0;

	bool is_gpu = false;

	inline int idx(int j, int k) const { return j + (k + mx) * (mx + 1); }

private:
	static inline complex** shared_basis = nullptr;
	static inline double* Ls = nullptr;
	static inline int* mxs = nullptr;
	static inline int* Ns = nullptr;
	static inline int num_basis = 0;

	complex* basis_x = nullptr;
	complex* basis_y = nullptr;

	inline int basis_idx(int jk, int xyi) const { return (jk + mx) * N + xyi; }

	static complex* add_basis(int mx, int N, double L);
	void init_basis();

public:
	Fourier2D(const Fourier2D& other);
	Fourier2D& operator=(const Fourier2D& other);
	Fourier2D(unsigned max_jk, double domain_Lx, double domain_Ly, unsigned num_xy, bool gpu_backend);
	~Fourier2D();

	void set(int j, int k, complex coef);
	complex get(int j, int k) const;

public:
	double operator()(double x, double y) const;

	Fourier2D FFT(const double* x_y_grid_values, bool is_gpu_ptr) const;

	void step_KS(double dt);

	void dump_grid(double* x_y_grid_values) const;
};

struct KS_App_Desc
{
	bool gpu = true;
	int mx = 48;
	int N = 256;
	double t = 0.0;
	double dt = 0.02;
	double Lx = 10.0;
	double Ly = 10.0;
	float stretch = 0.065f;
	float alpha = 0.8f;
	int micro_steps = 4;
};

class KS_App
{
private:
	KS_App_Desc ks_desc = {};
	Fourier2D fourier;

	bool screenshot = false;

public:
	KS_App(KS_App_Desc desc = {});

	void run();
};

