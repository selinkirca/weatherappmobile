import 'dart:io';
import 'dart:typed_data';
import 'dart:ui';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:google_mlkit_image_labeling/google_mlkit_image_labeling.dart';

void main() {
  runApp(const WeatherApp());
}

class WeatherApp extends StatelessWidget {
  const WeatherApp({super.key});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Hava Nasıl?',
      theme: ThemeData(
        brightness: Brightness.light,
        useMaterial3: true,
        fontFamily: 'Roboto',
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFFFB7BA2)),
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});
  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> with SingleTickerProviderStateMixin {
  File? _image;
  String _result = "Gökyüzünü Tara";
  String _confidence = "";
  Interpreter? _interpreter;
  List<String>? _labels;
  late final ImageLabeler _imageLabeler;
  bool _isBusy = false;
  final ImagePicker _picker = ImagePicker();
  late AnimationController _animController;
  late Animation<double> _fadeAnimation;

  @override
  void initState() {
    super.initState();
    loadModel();
    final ImageLabelerOptions options = ImageLabelerOptions(confidenceThreshold: 0.5);
    _imageLabeler = ImageLabeler(options: options);
    _animController = AnimationController(vsync: this, duration: const Duration(milliseconds: 1000));
    _fadeAnimation = CurvedAnimation(parent: _animController, curve: Curves.easeOut);
    _animController.forward();
  }

  Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/model.tflite');
      final labelData = await rootBundle.loadString('assets/labels.txt');
      _labels = labelData.split('\n').where((s) => s.isNotEmpty).toList();
      setState(() {});
    } catch (e) {
      debugPrint("Model Hatası: $e");
    }
  }

  String _translateLabel(String label) {
    String cleanLabel = label.trim();
    switch (cleanLabel) {
      case 'Cloudy':
        return 'Bulutlu';
      case 'Rain':
        return 'Yağmurlu';
      case 'Shine':
        return 'Güneşli';
      case 'Sunrise':
        return 'Gündoğumu';
      default:
        return cleanLabel;
    }
  }

  Future<void> pickImage(ImageSource source) async {
    if (_isBusy) return;
    try {
      final XFile? pickedFile = await _picker.pickImage(source: source);
      if (pickedFile == null) return;
      setState(() {
        _isBusy = true;
        _image = File(pickedFile.path);
        _result = "Analiz Ediliyor...";
        _confidence = "";
      });
      _animController.reset();
      _animController.forward();
      await Future.delayed(const Duration(milliseconds: 300));
      await runInference(_image!);
    } catch (e) {
      debugPrint("Hata: $e");
    } finally {
      setState(() {
        _isBusy = false;
      });
    }
  }

  Future<void> runInference(File imageFile) async {
    bool isValidWeatherImage = await _checkIfWeatherImage(imageFile);
    if (!isValidWeatherImage) {
      setState(() {
        _result = "Konu Dışı";
        _confidence = "Bu fotoğraf hava durumu\niçermiyor.";
      });
      return;
    }
    if (_interpreter == null || _labels == null) return;
    final imageData = await imageFile.readAsBytes();
    img.Image? originalImage = img.decodeImage(imageData);
    if (originalImage == null) return;
    img.Image resizedImage = img.copyResize(originalImage, width: 128, height: 128);
    var input = Float32List(1 * 128 * 128 * 3);
    var buffer = Float32List.view(input.buffer);
    int pixelIndex = 0;
    for (var y = 0; y < 128; y++) {
      for (var x = 0; x < 128; x++) {
        var pixel = resizedImage.getPixel(x, y);
        buffer[pixelIndex++] = pixel.r.toDouble();
        buffer[pixelIndex++] = pixel.g.toDouble();
        buffer[pixelIndex++] = pixel.b.toDouble();
      }
    }
    var outputShape = _interpreter!.getOutputTensor(0).shape;
    var outputBuffer = Float32List(outputShape[0] * outputShape[1]).reshape(outputShape);
    _interpreter!.run(input.reshape([1, 128, 128, 3]), outputBuffer);
    List<double> resultList = List.from(outputBuffer[0]);
    double maxScore = -1;
    int maxIndex = -1;
    for (int i = 0; i < resultList.length; i++) {
      if (resultList[i] > maxScore) {
        maxScore = resultList[i];
        maxIndex = i;
      }
    }
    setState(() {
      if (maxIndex != -1 && maxIndex < _labels!.length) {
        String rawLabel = _labels![maxIndex];
        _result = _translateLabel(rawLabel);
        _confidence = "Eşleşme: %${(maxScore * 100).toStringAsFixed(1)}";
      } else {
        _result = "Tanımlanamadı";
      }
    });
  }

  Future<bool> _checkIfWeatherImage(File file) async {
    try {
      final inputImage = InputImage.fromFile(file);
      final List<ImageLabel> labels = await _imageLabeler.processImage(inputImage);
      final List<String> allowedKeywords = [
        'Sky', 'Cloud', 'Nature', 'Atmosphere', 'Sun',
        'Sunset', 'Sunrise', 'Blue', 'Daytime', 'Cumulus',
        'Weather', 'Rain', 'Snow', 'Storm', 'Lightning', 'Landscape', 'Outdoors',
        'Horizon', 'Light', 'Afterglow'
      ];
      for (var label in labels) {
        if (allowedKeywords.contains(label.label)) {
          return true;
        }
      }
    } catch (e) {
      return true;
    }
    return false;
  }

  void _showModelMetrics(BuildContext context) {
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (context) {
        return DraggableScrollableSheet(
          initialChildSize: 0.85,
          minChildSize: 0.5,
          maxChildSize: 0.95,
          builder: (_, controller) {
            return ClipRRect(
              borderRadius: const BorderRadius.vertical(top: Radius.circular(30)),
              child: BackdropFilter(
                filter: ImageFilter.blur(sigmaX: 20, sigmaY: 20),
                child: Container(
                  decoration: BoxDecoration(
                    color: Colors.white.withOpacity(0.85),
                    borderRadius: const BorderRadius.vertical(top: Radius.circular(30)),
                    border: Border.all(color: Colors.white.withOpacity(0.9), width: 1),
                  ),
                  child: Column(
                    children: [
                      Center(
                        child: Container(
                          margin: const EdgeInsets.only(top: 15, bottom: 10),
                          width: 50,
                          height: 5,
                          decoration: BoxDecoration(
                            color: Colors.grey.withOpacity(0.4),
                            borderRadius: BorderRadius.circular(10),
                          ),
                        ),
                      ),
                      Padding(
                        padding: const EdgeInsets.only(bottom: 10),
                        child: Text(
                          "Model Performans Metrikleri",
                          style: TextStyle(
                            fontSize: 20,
                            fontWeight: FontWeight.bold,
                            color: Colors.pink.shade700,
                          ),
                        ),
                      ),
                      Divider(color: Colors.pink.shade100, thickness: 1),
                      Expanded(
                        child: ListView(
                          controller: controller,
                          padding: const EdgeInsets.all(20),
                          children: [
                            _buildMetricCard(context, "Eğitim ve Kayıp Grafiği", "assets/training_curves.png"),
                            const SizedBox(height: 20),
                            _buildMetricCard(context, "Karmaşıklık Matrisi", "assets/confusion_matrix.png"),
                            const SizedBox(height: 20),
                            _buildMetricCard(context, "ROC Eğrisi", "assets/roc_curve.png"),
                            const SizedBox(height: 40),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        );
      },
    );
  }

  Widget _buildMetricCard(BuildContext context, String title, String imagePath) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 10, bottom: 8),
          child: Text(
            title,
            style: TextStyle(
              fontWeight: FontWeight.w600,
              fontSize: 16,
              color: Colors.grey.shade800,
            ),
          ),
        ),
        GestureDetector(
          onTap: () {
            Navigator.push(
              context,
              MaterialPageRoute(
                builder: (context) => FullScreenImageViewer(imagePath: imagePath),
              ),
            );
          },
          child: Container(
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(20),
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withOpacity(0.1),
                  blurRadius: 10,
                  offset: const Offset(0, 5),
                ),
              ],
            ),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(20),
              child: Hero(
                tag: imagePath,
                child: Image.asset(
                  imagePath,
                  fit: BoxFit.contain,
                  errorBuilder: (c, o, s) => Container(
                    height: 200,
                    color: Colors.grey.shade200,
                    child: const Center(child: Text("Görsel Bulunamadı")),
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  @override
  void dispose() {
    _interpreter?.close();
    _imageLabeler.close();
    _animController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      extendBodyBehindAppBar: true,
      appBar: AppBar(
        backgroundColor: Colors.transparent,
        elevation: 0,
        centerTitle: true,
        title: Text(
          "Hava Nasıl?",
          style: TextStyle(
            fontSize: 26,
            fontWeight: FontWeight.w900,
            letterSpacing: 1.5,
            color: Colors.white,
            shadows: [
              Shadow(color: Colors.pinkAccent.withOpacity(0.6), blurRadius: 15),
            ],
          ),
        ),
        actions: [
          Container(
            margin: const EdgeInsets.only(right: 16),
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.2),
              shape: BoxShape.circle,
            ),
            child: IconButton(
              icon: const Icon(Icons.analytics_outlined, color: Colors.white),
              tooltip: "Model Grafikleri",
              onPressed: () => _showModelMetrics(context),
            ),
          )
        ],
      ),
      body: Stack(
        children: [
          Container(
            decoration: const BoxDecoration(
              gradient: LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: [
                  Color(0xFFff9a9e),
                  Color(0xFFfad0c4),
                  Color(0xFFfbc2eb),
                ],
              ),
            ),
          ),
          Positioned(
            top: -50,
            right: -50,
            child: _buildBlurCircle(const Color(0xFFFF6B6B), 250),
          ),
          Positioned(
            bottom: 100,
            left: -50,
            child: _buildBlurCircle(const Color(0xFFA18CD1), 300),
          ),
          BackdropFilter(
            filter: ImageFilter.blur(sigmaX: 30, sigmaY: 30),
            child: Container(
              color: Colors.white.withOpacity(0.1),
            ),
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 24.0),
              child: FadeTransition(
                opacity: _fadeAnimation,
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Spacer(),
                    _buildWhiteGlassCard(
                      height: 380,
                      child: _image == null
                          ? Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(Icons.wb_sunny_outlined,
                              size: 80, color: Colors.pinkAccent.withOpacity(0.5)),
                          const SizedBox(height: 20),
                          Text(
                            "Gökyüzünü Paylaş",
                            style: TextStyle(
                              color: Colors.pinkAccent.withOpacity(0.8),
                              fontSize: 18,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 1.0,
                            ),
                          ),
                        ],
                      )
                          : ClipRRect(
                        borderRadius: BorderRadius.circular(25),
                        child: Image.file(_image!, fit: BoxFit.cover, width: double.infinity),
                      ),
                    ),
                    const SizedBox(height: 40),
                    Column(
                      children: [
                        Text(
                          _result.toUpperCase(),
                          textAlign: TextAlign.center,
                          style: const TextStyle(
                            fontSize: 32,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                            letterSpacing: 1.5,
                            shadows: [
                              Shadow(color: Colors.black26, blurRadius: 10, offset: Offset(0, 4)),
                            ],
                          ),
                        ),
                        if (_confidence.isNotEmpty)
                          Container(
                            margin: const EdgeInsets.only(top: 12),
                            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
                            decoration: BoxDecoration(
                              color: Colors.white.withOpacity(0.5),
                              borderRadius: BorderRadius.circular(30),
                              border: Border.all(color: Colors.white),
                            ),
                            child: Text(
                              _confidence,
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                color: Colors.pink.shade700,
                                fontWeight: FontWeight.bold,
                                fontSize: 13,
                                letterSpacing: 1.0,
                              ),
                            ),
                          ),
                      ],
                    ),
                    const Spacer(),
                    Padding(
                      padding: const EdgeInsets.only(bottom: 30),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          _buildEqualButton(
                            icon: Icons.photo_library_rounded,
                            label: "GALERİ",
                            onTap: () => pickImage(ImageSource.gallery),
                          ),
                          const SizedBox(width: 30),
                          _buildEqualButton(
                            icon: Icons.camera_alt_rounded,
                            label: "KAMERA",
                            onTap: () => pickImage(ImageSource.camera),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBlurCircle(Color color, double size) {
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: color.withOpacity(0.6),
      ),
    );
  }

  Widget _buildWhiteGlassCard({required double height, required Widget child}) {
    return Container(
      height: height,
      width: double.infinity,
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(0.25),
        borderRadius: BorderRadius.circular(35),
        border: Border.all(color: Colors.white.withOpacity(0.6), width: 1.5),
        boxShadow: [
          BoxShadow(
            color: const Color(0xFFFB7BA2).withOpacity(0.2),
            blurRadius: 30,
            offset: const Offset(0, 15),
          ),
        ],
      ),
      child: Padding(
        padding: const EdgeInsets.all(15.0),
        child: child,
      ),
    );
  }

  Widget _buildEqualButton({
    required IconData icon,
    required String label,
    required VoidCallback onTap,
  }) {
    const double buttonSize = 75.0;
    return GestureDetector(
      onTap: onTap,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: buttonSize,
            height: buttonSize,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              gradient: const LinearGradient(
                colors: [Color(0xFFFF9A9E), Color(0xFFFECFEF)],
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
              ),
              boxShadow: [
                BoxShadow(
                  color: const Color(0xFFFF9A9E).withOpacity(0.5),
                  blurRadius: 15,
                  offset: const Offset(0, 8),
                ),
              ],
              border: Border.all(color: Colors.white.withOpacity(0.6), width: 2),
            ),
            child: Icon(
              icon,
              color: Colors.white,
              size: 34,
            ),
          ),
          const SizedBox(height: 12),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
            decoration: BoxDecoration(
                color: Colors.white.withOpacity(0.85),
                borderRadius: BorderRadius.circular(20),
                boxShadow: const [
                  BoxShadow(
                    color: Colors.black12,
                    blurRadius: 4,
                    offset: Offset(0, 2),
                  )
                ]),
            child: Text(
              label,
              style: const TextStyle(
                color: Color(0xFFFB7BA2),
                fontSize: 12,
                fontWeight: FontWeight.bold,
                letterSpacing: 1.0,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class FullScreenImageViewer extends StatelessWidget {
  final String imagePath;
  const FullScreenImageViewer({super.key, required this.imagePath});
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: Colors.transparent,
        elevation: 0,
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: Center(
        child: InteractiveViewer(
          panEnabled: true,
          minScale: 0.5,
          maxScale: 4.0,
          child: Hero(
            tag: imagePath,
            child: Image.asset(
              imagePath,
              fit: BoxFit.contain,
            ),
          ),
        ),
      ),
    );
  }
}