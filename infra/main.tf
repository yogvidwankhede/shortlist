# Cloud Run demo deployment. Validated in CI; never applied by CI.
terraform {
  required_version = ">= 1.5"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 6.0" }
  }
}

variable "project" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "image" { type = string }

provider "google" {
  project = var.project
  region  = var.region
}

resource "google_cloud_run_v2_service" "shortlist" {
  name     = "shortlist-demo"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    containers {
      image = var.image
      ports { container_port = 8080 }
      resources { limits = { cpu = "2", memory = "4Gi" } }
      startup_probe {
        http_get { path = "/healthz" }
        period_seconds    = 10
        failure_threshold = 30
      }
    }
  }
}
