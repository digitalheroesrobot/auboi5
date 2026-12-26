// Adapted from the existing OpenArmX isolated Qt5 RenderPanel host.
// The Qt6 application reparents this native X11 window, not a standalone RViz UI.
#include <chrono>
#include <csignal>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <QApplication>
#include <QColor>
#include <QPalette>
#include <QSizePolicy>
#include <QMainWindow>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/config.hpp>
#include <rviz_common/panel_dock_widget.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction.hpp>
#include <rviz_common/tool_manager.hpp>
#include <rviz_common/visualization_manager.hpp>
#include <rviz_common/window_manager_interface.hpp>
#include <rviz_common/yaml_config_reader.hpp>
#include <rviz_rendering/render_window.hpp>

namespace {
volatile std::sig_atomic_t stopping = 0;
void request_shutdown(int) { stopping = 1; }
}

class RenderPanelHost final : public QMainWindow, public rviz_common::WindowManagerInterface
{
public:
  RenderPanelHost()
  {
    setWindowFlags(Qt::Window | Qt::FramelessWindowHint | Qt::BypassWindowManagerHint);
    setWindowTitle("AUBO i5 RViz RenderPanel");
    setObjectName("AuboRvizHost");
    setMinimumSize(1, 1);
    setContentsMargins(0, 0, 0, 0);
    setAttribute(Qt::WA_StyledBackground, true);
    resize(800, 550);
    // Never present a standalone desktop window while awaiting reparenting.
    move(-20000, -20000);
    auto * central = new QWidget(this);
    central->setObjectName("AuboRvizCentral");
    central->setAttribute(Qt::WA_StyledBackground, true);
    central->setContentsMargins(0, 0, 0, 0);
    auto * layout = new QVBoxLayout(central);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    setCentralWidget(central);
    panel_ = new rviz_common::RenderPanel(central);
    panel_->setObjectName("AuboRvizRenderPanel");
    panel_->setAttribute(Qt::WA_StyledBackground, true);
    panel_->setContentsMargins(0, 0, 0, 0);
    panel_->setMinimumSize(1, 1);
    panel_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    layout->addWidget(panel_);
  }

  void initializeRviz(const QString & config_path)
  {
    QApplication::processEvents();
    panel_->getRenderWindow()->initialize();
    node_ = std::make_shared<rviz_common::ros_integration::RosNodeAbstraction>("aubo_rviz_renderpanel");
    manager_ = new rviz_common::VisualizationManager(panel_, node_, this, node_->get_raw_node()->get_clock());
    panel_->initialize(manager_);
    manager_->initialize();
    rviz_common::Config config;
    rviz_common::YamlConfigReader reader;
    reader.readFile(config, config_path);
    if (reader.error()) {
      throw std::runtime_error("Could not read replay RViz configuration: " + reader.errorMessage().toStdString());
    }
    // Reuse the existing three RobotModel displays, QoS, mesh markers and camera.
    manager_->load(config.mapGetChild("Visualization Manager"));
    manager_->setFixedFrame("world");
    auto * tools = manager_->getToolManager();
    auto * camera = tools->addTool("rviz_default_plugins/MoveCamera");
    tools->setDefaultTool(camera);
    tools->setCurrentTool(camera);
    manager_->startUpdate();
  }

  ~RenderPanelHost() override
  {
    if (manager_) {
      manager_->stopUpdate();
      delete manager_;
    }
  }
  QWidget * getParentWindow() override { return this; }
  rviz_common::PanelDockWidget * addPane(const QString &, QWidget *, Qt::DockWidgetArea, bool) override
  { return nullptr; }
  void setStatus(const QString &) override {}

private:
  rviz_common::RenderPanel * panel_{nullptr};
  rviz_common::VisualizationManager * manager_{nullptr};
  std::shared_ptr<rviz_common::ros_integration::RosNodeAbstraction> node_;
};

int main(int argc, char ** argv)
{
  if (argc != 4) return 2;
  const std::string config = argv[1], xid_file = argv[2], attached_file = argv[3];
  rclcpp::init(0, nullptr);
  QApplication app(argc, argv);
  // The renderer is a separate Qt5 process; it does not inherit the
  // PySide6 HUD stylesheet. Match the native window and Ogre clear color.
  QPalette palette = app.palette();
  palette.setColor(QPalette::Window, QColor("#07111D"));
  palette.setColor(QPalette::Base, QColor("#07111D"));
  palette.setColor(QPalette::AlternateBase, QColor("#0D1822"));
  palette.setColor(QPalette::Button, QColor("#132431"));
  palette.setColor(QPalette::Light, QColor("#203746"));
  palette.setColor(QPalette::Midlight, QColor("#203746"));
  palette.setColor(QPalette::Mid, QColor("#132431"));
  palette.setColor(QPalette::Dark, QColor("#07111D"));
  palette.setColor(QPalette::Shadow, QColor("#07111D"));
  palette.setColor(QPalette::WindowText, QColor("#D8E5ED"));
  palette.setColor(QPalette::Text, QColor("#D8E5ED"));
  palette.setColor(QPalette::ButtonText, QColor("#D8E5ED"));
  palette.setColor(QPalette::Highlight, QColor("#168496"));
  palette.setColor(QPalette::HighlightedText, QColor("#D8E5ED"));
  app.setPalette(palette);
  app.setStyleSheet(
    "QMainWindow#AuboRvizHost, QWidget#AuboRvizCentral, "
    "QWidget#AuboRvizRenderPanel { background-color: #07111D; "
    "border: 0px; margin: 0px; padding: 0px; }");
  std::signal(SIGINT, request_shutdown);
  std::signal(SIGTERM, request_shutdown);
  try {
    int result;
    {
    RenderPanelHost window;
    window.show();
    QApplication::processEvents();
    {
      std::ofstream out(xid_file);
      out << static_cast<unsigned long>(window.winId()) << std::endl;
      if (!out) throw std::runtime_error("Could not publish native window ID");
    }
    QTimer timer;
    bool initialized = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    QObject::connect(&timer, &QTimer::timeout, &app, [&]() {
      if (stopping) { app.quit(); return; }
      if (initialized) return;
      if (std::ifstream(attached_file).good()) {
        try {
          window.initializeRviz(QString::fromStdString(config));
          initialized = true;
        } catch (const std::exception & e) {
          RCLCPP_ERROR(rclcpp::get_logger("aubo_rviz_renderpanel"), "%s", e.what());
          app.exit(1);
        }
      } else if (std::chrono::steady_clock::now() > deadline) {
        RCLCPP_ERROR(rclcpp::get_logger("aubo_rviz_renderpanel"), "Native parent verification timed out");
        app.exit(1);
      }
    });
    timer.start(100);
    result = app.exec();
    timer.stop();
    }
    rclcpp::shutdown();
    return result;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(rclcpp::get_logger("aubo_rviz_renderpanel"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
}
