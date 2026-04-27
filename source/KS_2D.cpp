#include "KS_2D.h"
#include "cuda_backend.h"
#include "chaotic.h"

#include <string.h>
#include <stdlib.h>
#include <stdio.h>

// CUDA error pipeline definition.
void cuda_error(const char* msg, int line, const char* file) { UserError(line, file, msg).PopMessageBoxAbort(); }

/*
--------------------------------------------------------------------------------------------------------------------------
 Fourier2D Functions
--------------------------------------------------------------------------------------------------------------------------
*/

Fourier2D& Fourier2D::operator=(const Fourier2D& other)
{
	if (this == &other)
		return *this;

	if (mx != other.mx || is_gpu != other.is_gpu)
	{
		if (is_gpu) MemPool::free(values);
		else delete[] values;

		mx = other.mx;
		is_gpu = other.is_gpu;
		
		if (is_gpu) values = (complex*)MemPool::allocate((mx + 1) * (2 * mx + 1) * sizeof(complex));
		else values = new complex[(mx + 1) * (2 * mx + 1)]{};
	}
	basis_x = other.basis_x;
	basis_y = other.basis_y;
	Lx = other.Lx;
	Ly = other.Ly;
	N = other.N;

	if (is_gpu)
		cuda_methods::copy_gpu_to_gpu(values, other.values, (mx + 1) * (2 * mx + 1) * sizeof(complex));
	else
		for (int j = 0; j <= mx; j++)
		for (int k = -mx; k <= mx; k++)
			values[idx(j, k)] = other.values[idx(j, k)];

	return *this;
}

complex* Fourier2D::add_basis(int mx, int N, double L)
{
	constexpr double pi = 3.14159265358979;

	double delta = 2.0 * pi * L / N;

	int total_count = (2 * mx + 1) * N;

	complex* basis = new complex[total_count];

	for (int jk = -mx; jk <= mx; jk++)
		for (int xyi = 0; xyi < N; xyi++)
		{
			const double x = -pi * L + xyi * delta;

			const double exponent = -jk * x / L;

			basis[(jk + mx) * N + xyi] = complex{ cos(exponent), sin(exponent) };
		}

	int* new_Ns = new int[num_basis + 2];
	double* new_Ls = new double[num_basis + 2];
	int* new_mxs = new int[num_basis + 2];
	complex** new_basis = new complex * [num_basis + 2];

	for (int i = 0; i < num_basis; i++)
	{
		new_Ns[i] = Ns[i];
		new_Ls[i] = Ls[i];
		new_mxs[i] = mxs[i];
		new_basis[i] = shared_basis[i];
	}

	new_Ns[num_basis] = N;
	new_Ls[num_basis] = L;
	new_mxs[num_basis] = mx;
	new_basis[num_basis] = basis;

	if (num_basis)
	{
		delete[] Ns;
		delete[] Ls;
		delete[] mxs;
		delete[] shared_basis;
	}

	Ns = new_Ns;
	Ls = new_Ls;
	mxs = new_mxs;
	shared_basis = new_basis;
	num_basis++;

	return basis;
}

void Fourier2D::init_basis()
{
	if (is_gpu)
		return;

	for (int i = 0; i < num_basis; i++)
		if (mxs[i] == mx && Ns[i] == N && Ls[i] == Lx)
			basis_x = shared_basis[i];

	if (!basis_x)
		basis_x = add_basis(mx, N, Lx);

	for (int i = 0; i < num_basis; i++)
		if (mxs[i] == mx && Ns[i] == N && Ls[i] == Ly)
			basis_y = shared_basis[i];

	if (!basis_y)
		basis_y = add_basis(mx, N, Ly);
}

Fourier2D::Fourier2D(const Fourier2D& other)
{
	mx = other.mx;
	Lx = other.Lx;
	Ly = other.Ly;
	N = other.N;
	is_gpu = other.is_gpu;
	basis_x = other.basis_x;
	basis_y = other.basis_y;

	if (is_gpu) values = (complex*)MemPool::allocate((mx + 1) * (2 * mx + 1) * sizeof(complex));
	else values = new complex[(mx + 1) * (2 * mx + 1)]{};

	if (is_gpu)
		cuda_methods::copy_gpu_to_gpu(values, other.values, (mx + 1) * (2 * mx + 1) * sizeof(complex));
	else
		for (int j = 0; j <= mx; j++)
		for (int k = -mx; k <= mx; k++)
			values[idx(j, k)] = other.values[idx(j, k)];
}

Fourier2D::Fourier2D(unsigned max_jk, double domain_Lx, double domain_Ly, unsigned num_xy, bool gpu_backend)
{
	Lx = domain_Lx;
	Ly = domain_Ly;
	N = int(num_xy);
	mx = int(max_jk);
	is_gpu = gpu_backend;

	if (is_gpu) values = (complex*)MemPool::allocate((mx + 1) * (2 * mx + 1) * sizeof(complex));
	else values = new complex[(mx + 1) * (2 * mx + 1)]{};

	init_basis();
}

Fourier2D::~Fourier2D()
{
	if (is_gpu) MemPool::free(values);
	else delete[] values;
}

void Fourier2D::set(int j, int k, complex coef)
{
	if (j <= 0)
	{
		complex conj = coef.conj();
		if (is_gpu) cuda_methods::copy_cpu_to_gpu(&values[idx(-j, -k)], &conj, sizeof(complex));
		else values[idx(-j, -k)] = coef.conj();
	}
	if (j >= 0)
	{
		if (is_gpu) cuda_methods::copy_cpu_to_gpu(&values[idx(j, k)], &coef, sizeof(complex));
		else values[idx(j, k)] = coef;
	}

}

complex Fourier2D::get(int j, int k) const
{
	if (is_gpu)
	{
		complex val;
		int index = (j >= 0) ? idx(j, k) : idx(-j, -k);

		cuda_methods::copy_gpu_to_cpu(&val, &values[index], sizeof(complex));
		return (j >= 0) ? val : val.conj();
	}

	return (j >= 0) ? values[idx(j, k)] : values[idx(-j, -k)].conj();
}

double Fourier2D::operator()(double x, double y) const
{
	if (is_gpu)
		USER_ERROR("Fourier2D::operator() can only be called on CPU storage classes, use grid dumping instead.");

	double val = 0.0;

	for (int j = 0; j <= mx; j++)
	for (int k = -mx; k <= mx; k++)
	{
		const double exponent = j * x / double(Lx) + k * y / double(Ly);

		complex trig{ cos(exponent), sin(exponent) };
		
		complex coef = trig * values[idx(j, k)];

		val += (j ? 2.0 : 1.0) * coef.a;
	}
	return val;
}

Fourier2D Fourier2D::FFT(const double* grid, bool is_gpu_ptr) const
{
	double norm = 1.0 / double(N * N);

	Fourier2D out(mx, Lx, Ly, N, is_gpu);

	if (is_gpu)
	{
		if (!is_gpu_ptr)
		{
			double* gpu_grid = (double*)MemPool::allocate(N * N * sizeof(double));
			cuda_methods::copy_cpu_to_gpu(gpu_grid, grid, N * N * sizeof(double));
			fourier_methods::fft(gpu_grid, out.values, mx, N);
			MemPool::free(gpu_grid);
		}
		else
			fourier_methods::fft(grid, out.values, mx, N);
	}
	else
	{
		if (is_gpu_ptr)
			USER_ERROR("Sending a GPU ptr to a non-GPU FFT operation is not allowed");

		complex* temp = new complex[(mx + 1) * N]{};

		// First pass: transform in x.
		for (int j = 0; j <= mx; j++)
		for (int yi = 0; yi < N; yi++)
		{
			complex sum = 0.0;

			for (int xi = 0; xi < N; xi++)
				sum += grid[xi + yi * N] * basis_x[basis_idx(j, xi)];

			temp[j + yi * (mx + 1)] = sum;
		}

		// Second pass: transform in y.
		for (int j = 0; j <= mx; j++)
		for (int k = -mx; k <= mx; k++)
		{
			complex sum = 0.0;

			for (int yi = 0; yi < N; yi++)
				sum += temp[j + yi * (mx + 1)] * basis_y[basis_idx(k, yi)];

			out.values[idx(j, k)] = sum * norm;
		}
		delete[] temp;	
	}
	return out;
}

void Fourier2D::step_KS(double dt)
{
	if (is_gpu)
		fourier_methods::step_KS(dt, values, Lx, Ly, mx, N);
	else
	{
		// Generate full function grid.
		double* grid = new double[N * N];

		double inv_Lx = 1.0 / double(Lx);
		double inv_Ly = 1.0 / double(Ly);

		complex* temp_x = new complex[(mx + 1) * N]{};
		complex* temp_y = new complex[(mx + 1) * N]{};

		// First pass: sum over k for each j,y.
		for (int j = 0; j <= mx; j++)
		for (int yi = 0; yi < N; yi++)
		{
			complex sx{0.0, 0.0};
			complex sy{0.0, 0.0};

			for (int k = -mx; k <= mx; k++)
			{
				complex c = values[idx(j, k)];
				complex by = basis_y[basis_idx(k, yi)].conj();

				complex cx = c * complex{0.0, double(j) * inv_Lx};
				complex cy = c * complex{0.0, double(k) * inv_Ly};

				sx += cx * by;
				sy += cy * by;
			}

			double mult = j ? 2.0 : 1.0;

			temp_x[j + yi * (mx + 1)] = mult * sx;
			temp_y[j + yi * (mx + 1)] = mult * sy;
		}

		// Second pass: sum over j for each x,y.
		for (int yi = 0; yi < N; yi++)
		for (int xi = 0; xi < N; xi++)
		{
			double dx = 0.0;
			double dy = 0.0;

			for (int j = 0; j <= mx; j++)
			{
				complex bx = basis_x[basis_idx(j, xi)].conj();

				dx += (temp_x[j + yi * (mx + 1)] * bx).a;
				dy += (temp_y[j + yi * (mx + 1)] * bx).a;
			}

			grid[xi + yi * N] = dx * dx + dy * dy;
		}

		delete[] temp_x;
		delete[] temp_y;

		// FFT to obatin non-linear coefficients.
		Fourier2D nonl = FFT(grid, false);
		delete[] grid;

		// Apply PDE to coefficients:
		// u_t + D2u + D4u + 1/2 |Du|2 = 0
		for (int j = 0; j <= mx; j++)
		for (int k = -mx; k <= mx; k++)
		{
			int i = idx(j, k);

			double kx = double(j) / double(Lx);
			double ky = double(k) / double(Ly);

			double q2 = kx * kx + ky * ky;
			double linear = q2 - q2 * q2;

			// Using implicit for stability (not exactly the same but works better).
			values[i] = (values[i] - dt * 0.5 * nonl.values[i]) / (1.0 - dt * linear);
		}
		// Set average to 0.
		set(0, 0, 0.0);
	}
}

void Fourier2D::dump_grid(double* grid) const
{
	if (is_gpu)
	{
		double* gpu_grid = (double*)MemPool::allocate(N * N * sizeof(double));
		fourier_methods::dump_grid(gpu_grid, values, mx, N);
		cuda_methods::copy_gpu_to_cpu(grid, gpu_grid, N * N * sizeof(double));
		MemPool::free(gpu_grid);
	}
	else
	{
		complex* temp = new complex[(mx + 1) * N]{};

		// First pass: sum over k for each j,y.
		for (int j = 0; j <= mx; j++)
		for (int yi = 0; yi < N; yi++)
		{
			complex sum{0.0, 0.0};

			for (int k = -mx; k <= mx; k++)
				sum += values[idx(j, k)] * basis_y[basis_idx(k, yi)].conj();

			temp[j + yi * (mx + 1)] = (j ? 2.0 : 1.0) * sum;
		}

		// Second pass: sum over j for each x,y.
		for (int yi = 0; yi < N; yi++)
		for (int xi = 0; xi < N; xi++)
		{
			double val = 0.0;

			for (int j = 0; j <= mx; j++)
				val += (temp[j + yi * (mx + 1)] * basis_x[basis_idx(j, xi)].conj()).a;

			grid[xi + yi * N] = val;
		}

		delete[] temp;
	}
}

/*
--------------------------------------------------------------------------------------------------------------------------
 KS_App Functions
--------------------------------------------------------------------------------------------------------------------------
*/

struct static_rendering
{
	static inline double* grid = nullptr;
	static inline float stretch = 0.0f;
	static inline int N = 0;
	static inline float alpha = 0.8f;
	static inline Color top = Color::Red;
	static inline Color bottom = Color::Blue;

	static float ks_func(float, float)
	{
		static int counter = -1;

		counter = (counter + 1) % (N * N);
		return stretch * (float)grid[counter];
	}

	static Color heat_map(float, float, float z)
	{
		if (z > 1.0f) z = 1.0f;
		if (z < -1.0f) z = -1.0f;

		Color out = (z + 1) / 1.5 * top + (1 - z) / 1.5 * bottom;
		out.A = unsigned char(alpha * 255.0f);
		return out;
	}
};

#include "imgui.h"
class KS_GUI : public iGManager
{
private:
	KS_App_Desc& desc;
	Fourier2D& fourier;

	bool& schedule_screenshot;

	Color color_storage = {};		// Stores the previous color before editing.
	Color* color = nullptr;			// Pointer to the currently editing color.

	bool creating_new = false;
	Fourier2D last_save;
	Fourier2D stored;
	KS_App_Desc prev_desc = {};

	float new_Lx = 0.0f;
	float new_Ly = 0.0f;

public:
	KS_GUI(Window& w, KS_App_Desc& desc, Fourier2D& fourier, bool& screenshot) : iGManager(w, false), desc{ desc }, fourier{ fourier }, last_save{ fourier }, stored{ fourier }, schedule_screenshot{ screenshot } {}

	void render() override
	{
		// We now render the main widgets window.
		if (ImGui::Begin("KS Settings", NULL, ImGuiWindowFlags_MenuBar))
		{
			// If it is the first call of this imgui context it will set some defaults.
			ImGui::SetWindowPos(ImVec2(2, 2), ImGuiCond_Once);
			ImGui::SetWindowCollapsed(true, ImGuiCond_Once);
			ImGui::SetWindowSize(ImVec2(315.f, 145.f), ImGuiCond_Once);

			// Render the selectors if they exist.
			if (ImGui::BeginMenuBar())
			{
				if (ImGui::BeginMenu("System"))
				{
					if (ImGui::MenuItem("New"))
					{
						creating_new = true;
						stored = fourier;
						prev_desc = desc;

						new_Lx = (float)fourier.Lx;
						new_Ly = (float)fourier.Ly;

						fourier = Fourier2D(desc.mx, desc.Lx, desc.Ly, desc.N, desc.gpu);
						desc.t = 0;
						desc.dt = 0;
					}
					if (ImGui::MenuItem("Reset"))
					{
						fourier = last_save;
						desc.t = 0.0;
					}
					if (ImGui::MenuItem("Edit"))
					{
						creating_new = true;
						stored = fourier;
						prev_desc = desc;

						new_Lx = (float)fourier.Lx;
						new_Ly = (float)fourier.Ly;
					}
					if (ImGui::MenuItem("Load", nullptr, nullptr, false))
					{
					}
					if (ImGui::MenuItem("Save", nullptr, nullptr, false))
					{
					}
					if (ImGui::MenuItem("Capture"))
						schedule_screenshot = true;

					ImGui::EndMenu();
				}
				if (ImGui::BeginMenu("Coloring"))
				{
					if (ImGui::MenuItem("Top Color"))
						color = &static_rendering::top;

					if (ImGui::MenuItem("Bottom Color"))
						color = &static_rendering::bottom;

					if (ImGui::MenuItem("Reset"))
					{
						static_rendering::top = Color::Red;
						static_rendering::bottom = Color::Blue;
					}
					ImGui::EndMenu();
				}
				ImGui::EndMenuBar();
			}

			ImGui::Text("t = %.4lf", desc.t);
			ImGui::Spacing();

			float dt = (float)desc.dt;
			ImGui::SliderFloat("dt", &dt, 0.f, 0.1f);
			desc.dt = (dt > 0.f && !creating_new) ? (double)dt : 0.0;

			ImGui::SliderFloat("alpha", &desc.alpha, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);

			ImGui::SliderFloat("stretch", &desc.stretch, 0.0f, 1.0f);
		}
		ImGui::End();

		// If we are holding a color in the pointer run the color editor for that color.
		if (color)
		{
			if (ImGui::Begin(" Color editor", NULL, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse))
			{
				ImGui::SetWindowSize(ImVec2(350, 340), ImGuiCond_Once);

				ImGui::Text("Color:");

				// First do one of the default ImGui color pickers.
				_float4color col = color->getColor4();
				// The reason why we can send &col as a float*, is because _float4 and Vector*f 
				// structs are tightly packed and can be interpreted as float*.
				ImGui::ColorPicker4("", (float*)&col);
				*color = Color(col);

				// Cancel buttor returns to the buffer and exits edition.
				ImGui::SetCursorPos(ImVec2(250, 220));
				if (ImGui::Button("Cancel", ImVec2(80, 45)))
				{
					*color = color_storage;
					color = nullptr;
				}
				// Apply button, exits edition.
				ImGui::SetCursorPos(ImVec2(250, 272));
				if (ImGui::Button("Apply", ImVec2(80, 45)))
					color = nullptr;
			}
			ImGui::End();
		}

		if (creating_new)
		{
			if (ImGui::Begin("Fourier Editor", NULL, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse))
			{
				ImGui::SetWindowSize(ImVec2(350, 265), ImGuiCond_Once);

				static int j = 1;
				static int k = -1;

				ImGui::Text("Select the J,K coefficient to modify:");

				ImGui::SliderInt(" J", &j, -desc.mx, desc.mx, "%d", ImGuiSliderFlags_AlwaysClamp);
				ImGui::SliderInt(" K", &k, -desc.mx, desc.mx, "%d", ImGuiSliderFlags_AlwaysClamp);

				ImGui::Spacing();
				ImGui::Text("Select the values for the coefficient:");

				complex val = fourier.get(j, k);
				float re = (float)val.a;
				float im = (float)val.b;
				ImGui::SliderFloat(" val RE", &re, -2.0f, 2.0f);
				ImGui::SliderFloat(" val IM", &im, -2.0f, 2.0f);

				ImGui::Spacing();
				ImGui::Text("Select the domain extensions:");

				ImGui::SliderFloat(" Lx", &new_Lx, 0.0f, 20.0f);
				ImGui::SliderFloat(" Ly", &new_Ly, 0.0f, 20.0f);

				fourier.set(j, k, { double(re), double{im} });

				ImGui::SetCursorPos({ 10,230 });
				if (ImGui::Button("Cancel", ImVec2(160, 25)))
				{
					creating_new = false;
					desc = prev_desc;
					fourier = stored;
				}

				ImGui::SetCursorPos({ 180,230 });
				if (ImGui::Button("Apply", ImVec2(160, 25)))
				{
					fourier.Lx = (double)new_Lx;
					fourier.Ly = (double)new_Ly;
					fourier.basis_x = nullptr;
					fourier.basis_y = nullptr;
					fourier.init_basis();

					last_save = fourier;
					creating_new = false;
					desc.dt = prev_desc.dt;
				}
			}
			ImGui::End();
		}
	}
};

struct event_data
{
	Window* window; 
	float scale; 
	Quaternion rot_free = { -0.25f, 0.5f, 0.4f, 0.2f };
	Quaternion d_rot_free = 1.0f;
	Vector2i last_mouse = {};
	Vector2i new_mouse = {};
	bool dragging = false;
};

void evemt_manager(event_data& data)
{
	// We get the scene perspective data from the window.
	Quaternion observer = data.window->graphics().getObserver();
	Vector2i dim = data.window->getDimensions() / 2;
	data.scale = data.window->graphics().getScale();

	// If no focus, accumulate rotation and leave.
	if (!data.window->hasFocus())
	{
		data.rot_free *= data.d_rot_free;
		return;
	}

	// Get the mouse wheel spin change
	float d_mouse_wheel = (float)Mouse::getWheel();

	// Get the mouse new position. If you were not dragging just in 
	// case set the last position to the new one. We don't want big 
	// spins due to sudden mouse changes.
	data.last_mouse = data.new_mouse;
	data.new_mouse = Mouse::getPosition();
	if (!data.dragging && Mouse::isButtonPressed(Mouse::Left))
		data.last_mouse = data.new_mouse, data.dragging = true;
	else if (!Mouse::isButtonPressed(Mouse::Left))
		data.dragging = false;

	// Convert the mouse position to R2 given the window dimensions and scale.
	Vector2f R2_last_mouse = { (data.last_mouse.x - dim.x) / data.scale, -(data.last_mouse.y - dim.y) / data.scale };
	Vector2f R2_new_mouse = { (data.new_mouse.x - dim.x) / data.scale, -(data.new_mouse.y - dim.y) / data.scale };

	// Convert the positions to the sphere given the observer and the projections of the mouse to the sphere.
	Vector3f p0 = { R2_last_mouse.x, R2_last_mouse.y, -2.0f };
	Vector3f p1 = { R2_new_mouse.x,  R2_new_mouse.y, -2.0f };

	Vector3f S2_last_mouse = (observer.inv() * Quaternion(p0) * observer).getVector().normal();
	Vector3f S2_new_mouse = (observer.inv() * Quaternion(p1) * observer).getVector().normal();

	if (data.dragging)
	{
		// Get the rotation quaternon that would take you in a straight line from last S2 mouse position to new S2 mouse position.
		Quaternion rot = (Quaternion(S2_new_mouse * S2_last_mouse) + 1.f + (S2_last_mouse ^ S2_new_mouse)).normal();

		// Add some wheel spin into the mix.
		Quaternion wheel_spin = Quaternion::Rotation(S2_new_mouse, d_mouse_wheel / 18000.f);

		// Add some momentum into the mix based on how much the new mouse position would drag you down.
		Quaternion momentum = fabsf(data.d_rot_free.r) < 1.f - 1e-6f ?
			(data.d_rot_free + (1.f - fabsf(data.d_rot_free.getVector().normal() ^ S2_new_mouse))).normal() :
			Quaternion(1.f);

		// Compose to get the final free rotation
		data.d_rot_free = wheel_spin * rot * momentum;
	}
	// If not dragging use the wheel value to update the scale
	else data.scale *= powf(1.1f, d_mouse_wheel / 120.f);

	// Accumulate the rotation.
	data.rot_free *= data.d_rot_free;
}

KS_App::KS_App(KS_App_Desc desc) :
	fourier{ (unsigned)desc.mx, desc.Lx, desc.Ly, (unsigned)desc.N, desc.gpu },
	ks_desc{ desc }
{
	if (!static_rendering::grid)
		static_rendering::grid = new double[desc.N * desc.N];

	//fourier.set(1, 0, { 0.0, -0.5 });  // sin(x)
	//fourier.set(0, 1, { 0.0, -0.5 });  // sin(y)

	//fourier.set(1, 1, { 0.5,  0.0 });  // cos(x + y)

	//fourier.set(4, 4, { 0.0, -0.5 });  // sin(4x + 4y)

	//fourier.set(7, 0, { 0.5,  0.0 });  // cos(7x)
	//fourier.set(0, 7, { 0.5,  0.0 });  // cos(7y)

	fourier.set( 1, 0, complex{ 1.4, -1.4 });
	fourier.set(-1, 1, complex{ 0.5,  0.4 });
	fourier.set( 2, 3, complex{ 2.5,  1.3 });

	fourier.dump_grid(static_rendering::grid);
	static_rendering::stretch = ks_desc.stretch;
	static_rendering::N = ks_desc.N;
}

void KS_App::run()
{
	WINDOW_DESC win_desc = { "Kuramoto-Sivashinsky 2D-System" };
	win_desc.window_dim = { 1080, 720 };

	Window window(&win_desc);
	window.enableTransparency();
	KS_GUI gui(window, ks_desc, fourier, screenshot);

	SURFACE_DESC desc = {};
	desc.enable_updates = true;
	desc.type = SURFACE_DESC::EXPLICIT_SURFACE;
	desc.explicit_func = static_rendering::ks_func;
	desc.coloring = SURFACE_DESC::OUTPUT_FUNCTION_COLORING;
	desc.enable_transparency = true;
	desc.output_color_func = static_rendering::heat_map;
	desc.enable_illuminated = false;
	desc.num_u = ks_desc.N;
	desc.num_v = ks_desc.N;
	desc.range_u = { -3.14159f, 3.14159f };
	desc.range_v = { -3.14159f, 3.14159f };

	Surface ks_surface(&desc);

	desc.enable_transparency = false;
	Surface opaque_ks_surface(&desc);

	event_data data = { &window };
	Image screen_image = {};

	while (Window::processEvents() != window.getID())
	{
		evemt_manager(data);

		Surface& surf = (ks_desc.alpha < 1.0f) ? ks_surface : opaque_ks_surface;

		if (ks_desc.alpha < 1.0f)
		{
			if (!window.isTransparencyEnabled())
				window.enableTransparency();
		}
		else
		{
			if (window.isTransparencyEnabled())
				window.disableTransparency();
		}

		surf.updateRotation(data.rot_free);
		window.setScale(data.scale);

		window.setTitle("Kuramoto-Sivashinsky 2D-System - %u fps", unsigned(window.getFramerate() + 0.5f));

		if(ks_desc.dt != 0.0)
			for (int i = 0; i < ks_desc.micro_steps; i++)
				fourier.step_KS(ks_desc.dt);

		ks_desc.t += ks_desc.micro_steps * ks_desc.dt;

		fourier.dump_grid(static_rendering::grid);
		static_rendering::stretch = ks_desc.stretch;
		static_rendering::N = ks_desc.N;
		static_rendering::alpha = ks_desc.alpha;

		window.setRenderTarget();
		window.clearBuffer();

		surf.updateShape();
		surf.Draw();

		if (screenshot)
		{
			window.scheduleFrameCapture(&screen_image, false);
			screenshot = false;
		}

		window.pushFrame();

		if (screen_image.width() != 0)
		{
			screen_image.save("capture.bmp");
			screen_image.reset(0, 0);
		}
	}
}
