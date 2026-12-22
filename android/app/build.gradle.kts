plugins {
    id("com.android.application")
}

android {
    namespace = "dev.rli.android"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.rli.android"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    // rli-server is run as a program from nativeLibraryDir, so it must be extracted on install.
    packaging { jniLibs { useLegacyPackaging = true } }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
